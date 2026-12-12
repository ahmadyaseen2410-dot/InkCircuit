import re, copy
UNITS={'ohm':1,'Ω':1,'kΩ':1e3,'kohm':1e3,'MΩ':1e6,'Mohm':1e6,'V':1,'mV':1e-3,'A':1,'mA':1e-3,'F':1,'uF':1e-6,'µF':1e-6,'nF':1e-9,'H':1,'mH':1e-3}
TYPE_UNIT={'resistor':'ohm','voltage.dc':'V','voltage.battery':'V','current.dc':'A','capacitor.unpolarized':'F','inductor':'H','inductor.ferrite':'H'}
def parse_value(s, expected):
 m=re.fullmatch(r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?)\s*([A-Za-zµΩ]*)\s*',s,re.I)
 if not m: raise ValueError('Could not read value: '+s)
 n=float(m.group(1)); u=m.group(2)
 if not u:
  if expected=='ohm': return n
  u=expected
 aliases={'k':'kΩ','K':'kΩ','M':'MΩ','m':'mV' if expected=='V' else 'mA' if expected=='A' else 'mH' if expected=='H' else 'mF','uF':'µF','uf':'µF','ohms':'ohm','Ohm':'ohm'}
 u=aliases.get(u,u)
 norm={'Ω':'ohm','kΩ':'ohm','kohm':'ohm','MΩ':'ohm','Mohm':'ohm','ohm':'ohm','V':'V','mV':'V','A':'A','mA':'A','F':'F','µF':'F','uF':'F','nF':'F','H':'H','mH':'H'}
 factors={'Ω':1,'kΩ':1e3,'kohm':1e3,'MΩ':1e6,'Mohm':1e6,'ohm':1,'V':1,'mV':1e-3,'A':1,'mA':1e-3,'F':1,'µF':1e-6,'uF':1e-6,'nF':1e-9,'H':1,'mH':1e-3}
 if u not in factors or norm[u]!=expected: raise ValueError(f'Unit {u} is incompatible; expected {expected}.')
 return n*factors[u]
def parse(text, graph):
 text=text.strip(); cs=graph['components']; ops=[]
 if text.lower() in ('undo','undo changes'): return 'undo',[]
 clauses=re.split(r'\s+and\s+(?=(?:set|change|increase|decrease|double|halve|replace)\b)',text,flags=re.I)
 for s in clauses:
  m=re.fullmatch(r'(?:set|change)\s+all\s+(resistors|capacitors|inductors|voltage sources|current sources)\s+to\s+(.+)',s,re.I)
  if m:
   typ={'resistors':'resistor','capacitors':'capacitor.unpolarized','inductors':'inductor','voltage sources':'voltage.dc','current sources':'current.dc'}[m.group(1).lower()]; unit=TYPE_UNIT[typ]; value=parse_value(m.group(2),unit); targets=[c for c in cs if c['type']==typ or (typ=='voltage.dc' and c['type']=='voltage.battery')]
   if not targets: raise ValueError('No matching components of that type.')
   ops.extend((c['id'],value,unit) for c in targets); continue
  m=re.fullmatch(r'(?:set|change)\s+([A-Za-z]\d+)\s+to\s+(.+)',s,re.I)
  if m:
   c=lookup(cs,m.group(1)); unit=TYPE_UNIT.get(c['type']);
   if not unit: raise ValueError('That component does not have an editable scalar value.')
   ops.append((c['id'],parse_value(m.group(2),unit),unit)); continue
  m=re.fullmatch(r'(double|halve)\s+([A-Za-z]\d+)',s,re.I)
  if m:
   c=lookup(cs,m.group(2));unit=TYPE_UNIT.get(c['type']);
   if not unit or c.get('value') is None: raise ValueError('Component has no editable value.')
   ops.append((c['id'],c['value']*(2 if m.group(1).lower()=='double' else .5),unit));continue
  m=re.fullmatch(r'(increase|decrease)\s+([A-Za-z]\d+)\s+by\s+(\d+(?:\.\d+)?)\s*%',s,re.I)
  if m:
   c=lookup(cs,m.group(2));unit=TYPE_UNIT.get(c['type']);
   if not unit or c.get('value') is None: raise ValueError('Component has no editable value.')
   factor=1+float(m.group(3))/100*(1 if m.group(1).lower()=='increase' else -1);ops.append((c['id'],c['value']*factor,unit));continue
  raise ValueError('Command not understood: '+s)
 return 'apply',ops
def lookup(cs,cid):
 found=[c for c in cs if c['id'].lower()==cid.lower() or c.get('original_id','').lower()==cid.lower()]
 if len(found)!=1: raise ValueError('Unknown or ambiguous component: '+cid)
 return found[0]
def apply(graph,ops):
 out=copy.deepcopy(graph)
 for cid,v,u in ops:
  c=lookup(out['components'],cid)
  if not isinstance(v,(int,float)) or v<=0: raise ValueError('Values must be greater than zero.')
  c['value']=v;c['unit']=u
 return out
