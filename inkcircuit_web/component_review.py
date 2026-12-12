"""Conservative post-recognition cleanup and electrical value editing."""
import copy
import math
import re
import unicodedata


TYPE_UNITS = {
    'resistor': 'ohm', 'voltage.dc': 'V', 'voltage.battery': 'V',
    'current.dc': 'A', 'capacitor.unpolarized': 'F', 'inductor': 'H',
    'inductor.ferrite': 'H',
}
UNIT_FAMILIES = {
    'ohm': ('resistor',), 'V': ('voltage',), 'A': ('current',),
    'F': ('capacitor',), 'H': ('inductor',),
}
PREFIX_SCALE = {'': 1.0, 'p': 1e-12, 'n': 1e-9, 'u': 1e-6,
                'm': 1e-3, 'k': 1e3, 'M': 1e6, 'G': 1e9}


def canonical_unit(unit):
    value = unicodedata.normalize('NFKC', str(unit or '')).strip()
    if value.lower() in ('ohm', 'ohms') or value in ('\u03a9', '\u2126'):
        return 'ohm'
    return {'v': 'V', 'a': 'A', 'f': 'F', 'h': 'H'}.get(value.lower(), value)


def parse_value(text, expected=None):
    """Parse an explicit electrical value; bare numbers use the component unit."""
    text = unicodedata.normalize('NFKC', str(text or '')).strip()
    text = text.replace('\u03bc', 'u').replace('\u00b5', 'u').replace('\u03a9', 'ohm').replace('\u2126', 'ohm')
    match = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([pnumkKMG]?)(?:\s*)(ohms?|[VvAaFfHh])', text, re.I)
    if not match:
        if expected is None or not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', text):
            raise ValueError('Enter a value with an electrical unit, such as 5V, 10kΩ, or 4.7µF.')
        number, prefix, unit = float(text), '', expected
    else:
        number = float(match.group(1))
        prefix = match.group(2).replace(' ', '')
        raw_unit = match.group(3)
        unit = 'ohm' if raw_unit.lower().startswith('ohm') else canonical_unit(raw_unit)
        if unit == 'ohm' and prefix == 'k':
            prefix = 'k'
    if prefix not in PREFIX_SCALE:
        raise ValueError('Unsupported electrical prefix.')
    unit = canonical_unit(unit)
    if expected and unit != canonical_unit(expected):
        raise ValueError(f'Unit {unit} is incompatible; expected {canonical_unit(expected)}.')
    value = number * PREFIX_SCALE[prefix]
    if not math.isfinite(value) or (expected and canonical_unit(expected) in ('ohm', 'F', 'H') and value <= 0):
        raise ValueError('Passive component values must be finite and greater than zero.')
    return value, unit


def _box(box):
    try:
        x, y, X, Y = map(float, box)
        if not all(map(math.isfinite, (x, y, X, Y))) or X <= x or Y <= y:
            return None
        return x, y, X, Y
    except (TypeError, ValueError):
        return None


def _duplicate(a, b):
    if a.get('type') != b.get('type'):
        return False
    aa, bb = _box(a.get('bbox')), _box(b.get('bbox'))
    if not aa or not bb:
        return False
    x, y, X, Y = aa
    l, t, r, bot = bb
    intersection = max(0.0, min(X, r) - max(x, l)) * max(0.0, min(Y, bot) - max(y, t))
    area_a, area_b = (X-x)*(Y-y), (r-l)*(bot-t)
    cover = intersection / min(area_a, area_b)
    union = area_a + area_b - intersection
    iou = intersection / union if union else 0.0
    center_distance = math.hypot((x+X-l-r)/2, (y+Y-t-bot)/2)
    scale = max(math.hypot(X-x, Y-y), math.hypot(r-l, bot-t), 1.0)
    # Require near-containment and aligned centers: partial overlaps between neighbors survive.
    return cover >= 0.94 and iou >= 0.88 and center_distance <= 0.12 * scale


def _distance(a, b):
    x, y, X, Y = a
    l, t, r, bot = b
    dx = max(l-X, x-r, 0.0)
    dy = max(t-Y, y-bot, 0.0)
    return math.hypot(dx, dy)


def clean_recognition(metadata):
    """Drop only near-identical same-class boxes, prefer confidence, then reassociate text."""
    data = copy.deepcopy(metadata)
    comps = list(data.get('components') or [])
    ranked = sorted(enumerate(comps), key=lambda item: float(item[1].get('confidence') or 0), reverse=True)
    kept, removed, remap = [], [], {}
    for original_index, comp in ranked:
        duplicate = next((prior for prior in kept if _duplicate(prior, comp)), None)
        if duplicate is None:
            kept.append(comp)
        else:
            loser, winner = comp, duplicate
            loser_id, winner_id = loser.get('id'), winner.get('id')
            if loser_id and winner_id:
                remap[loser_id] = winner_id
            removed.append({'id': loser_id, 'kept': winner_id, 'type': loser.get('type'),
                            'confidence': loser.get('confidence'), 'kept_confidence': winner.get('confidence'),
                            'bbox': loser.get('bbox'),
                            'reason': 'near-identical same-class box; higher-confidence detection retained'})
    kept.sort(key=lambda c: next((i for i, old in enumerate(comps) if old is c), len(comps)))
    data['components'] = kept
    previous = data.get('duplicate_detections') or []
    combined = previous + removed
    data['duplicate_detections'] = list({(item.get('id'), item.get('kept'), tuple(item.get('bbox') or [])): item for item in combined}.values())
    for text in data.get('texts') or []:
        if text.get('associated_with') in remap:
            text['associated_with'] = remap[text['associated_with']]

    # Rebuild all non-manual text associations globally so a label formerly tied
    # between duplicate boxes can attach to the retained component.
    old_values = {c.get('id'): (c.get('value'), canonical_unit(c.get('unit'))) for c in kept}
    for comp in kept:
        comp['labels'] = []
        if not comp.get('manual_value'):
            comp['value'], comp['unit'] = None, None
    texts = data.get('texts') or []
    if not texts:
        for comp in kept:
            if not comp.get('manual_value'):
                value, unit = old_values.get(comp.get('id'), (None, None))
                if value is not None and canonical_unit(unit) == TYPE_UNITS.get(comp.get('type')):
                    comp['value'], comp['unit'] = value, TYPE_UNITS[comp['type']]
    occupied = set()
    diagonal = math.hypot(*(data.get('image_size') or [1, 1])) or 1.0
    for text in sorted(texts, key=lambda t: float(t.get('ocr_confidence') or t.get('confidence') or 0), reverse=True):
        parsed = text.get('parsed')
        if not parsed:
            try:
                value_guess, unit_guess = parse_value(text.get('text'))
                parsed = {'value': value_guess, 'unit': unit_guess}
                text['parsed'] = parsed
            except ValueError:
                parsed = None
        try:
            if parsed:
                unit = canonical_unit(parsed.get('unit'))
                value = float(parsed.get('value'))
                if not math.isfinite(value):
                    parsed = None
                else:
                    parsed = {'value': value, 'unit': unit}
                    text['parsed'] = parsed
            if parsed:
                unit = canonical_unit(parsed.get('unit'))
                candidates = [c for c in kept if c.get('id') not in occupied
                              and c.get('type', '').split('.')[0] in UNIT_FAMILIES.get(unit, ())]
            else:
                candidates = []
        except (TypeError, ValueError):
            candidates = []
            parsed = None
        # Keep legacy non-value labels (for example LED) tied to the closest diode.
        if not parsed and str(text.get('text', '')).strip().upper() == 'LED':
            candidates = [c for c in kept if c.get('id') not in occupied and c.get('type', '').startswith('diode')]
        tb = _box(text.get('bbox'))
        ranked_candidates = sorted((( _distance(_box(c.get('bbox')), tb), c) for c in candidates
                                    if tb and _box(c.get('bbox'))), key=lambda item: item[0])
        chosen = None
        if ranked_candidates:
            d1, first = ranked_candidates[0]
            if d1 <= 0.20 * diagonal:
                if len(ranked_candidates) == 1 or ranked_candidates[1][0] - d1 >= 0.01 * diagonal:
                    chosen = first
        if chosen is None:
            text['associated_with'] = None
            continue
        text['associated_with'] = chosen.get('id')
        chosen.setdefault('labels', []).append(text.get('text', ''))
        occupied.add(chosen.get('id'))
        if parsed:
            expected = TYPE_UNITS.get(chosen.get('type'))
            if expected and unit == expected and not chosen.get('manual_value') and (expected in ('V', 'A') or value > 0):
                chosen['value'], chosen['unit'] = value, expected
    data['unassigned_texts'] = [str(t.get('text', '')) for t in texts if t.get('associated_with') is None]
    return data


def edit_component(metadata, component_id, action, value=None):
    data = copy.deepcopy(metadata)
    comps = data.get('components') or []
    found = [c for c in comps if str(c.get('id', '')).casefold() == str(component_id).casefold()]
    if len(found) != 1:
        raise ValueError(f'Unknown or ambiguous component: {component_id}')
    comp = found[0]
    if action == 'delete':
        data['components'].remove(comp)
        for text in data.get('texts') or []:
            if text.get('associated_with') == component_id:
                text['associated_with'] = None
    elif action == 'set_value':
        expected = TYPE_UNITS.get(comp.get('type'))
        if not expected:
            raise ValueError('This component type does not have an editable scalar value.')
        number, unit = parse_value(value, expected)
        if expected in ('ohm', 'F', 'H') and number <= 0:
            raise ValueError('Passive component values must be greater than zero.')
        comp.update(value=number, unit=unit, manual_value=True, manual_value_text=str(value))
    else:
        raise ValueError('Unsupported component review action.')
    return clean_recognition(data)
