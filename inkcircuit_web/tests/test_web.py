"""API and orchestration tests. Uses temporary stub stages; no production models needed."""
import io
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from PIL import Image
from inkcircuit_web.server import Workspace, make_server, save, MAX_UPLOAD


class FixtureWorkspace(Workspace):
    """Explicit test doubles: never included in the production server's execution path."""
    def health(self):
        return {'ready':True,'missing':[],'busy':self.active is not None,'mode':'DC operating point','version':'test'}
    def call(self, folder, stage, script, args=(), stdin=None, timeout=300, check=True):
        with (folder/'pipeline.log').open('a') as f:f.write('Fixture: '+stage+'\n')
        image=folder/(folder.name+'.jpg')
        graphdir=folder/'connectivity'/folder.name
        metadata={'image':str(image),'image_size':[640,400],'components':[{'id':'R1','type':'resistor','value':220,'unit':'ohm'}]}
        c={'id':'R1','type':'resistor','value':220,'unit':'ohm','connections':[{'node':'N1'},{'node':'N2'}]}
        if stage=='Recognition':
            assert stdin.strip()==image.relative_to(self.root).as_posix()
            save(self.root/'outputs/ocr/results'/(folder.name+'.json'),metadata)
        elif stage=='Connectivity':
            graphdir.mkdir(parents=True)
            save(graphdir/'circuit_graph.json',{'components':[c]})
            save(graphdir/'review.json',{'issues':[],'notes':[]})
            shutil.copyfile(image,graphdir/'connectivity.jpg')
        elif stage=='Ngspice':
            run=graphdir/'simulation_auto'/'fixture';run.mkdir(parents=True)
            blocked=self.get(folder.name)['filename']=='blocked.png'
            save(run/'status.json',{'status':'skipped' if blocked else 'simulated_unverified','errors':['Unsupported component: transistor.bjt'] if blocked else [],'assumptions':['Fixture only']})
            if blocked:return 1
            save(run/'circuit_graph_auto.json',{'components':[c]})
            (run/'circuit.cir').write_text('Fixture netlist')
            (run/'simulation.log').write_text('Fixture log')
        elif stage=='Digital schematic':
            run=Path(args[1]); (run/'digital_simulation.html').write_text('<html>Fixture digital</html>'); (run/'digital_schematic.svg').write_text('<svg xmlns="http://www.w3.org/2000/svg"/>');save(run/'digital_topology.json',{'fixture':True});save(run/'simulation_results.json',{'components':[c],'nodes':{},'analysis':'fixture'})
        elif stage=='Handwritten view':
            if self.get(folder.name)['filename']=='partial.png':
                from inkcircuit_web.server import StageError
                raise StageError('Fixture renderer failure')
            run=Path(args[3]);(run/'visual_simulation.html').write_text('<html>Fixture handwritten</html>')
        return 0


class WebTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)
        self.server=make_server(self.root,port=0);self.server.workspace=FixtureWorkspace(self.root)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.url='http://127.0.0.1:'+str(self.server.server_port)
        buf=io.BytesIO();Image.new('RGB',(640,400),'white').save(buf,format='PNG');self.raw=buf.getvalue()
    def tearDown(self):
        self.wait_idle();self.server.shutdown();self.server.server_close();self.tmp.cleanup()
    def get(self,path):
        with urlopen(self.url+path,timeout=5) as r:return r.read()
    def post(self,raw=None,name='test.png',headers=None):
        h={'X-InkCircuit-Upload':'1','X-Filename':name,'Content-Type':'application/octet-stream'} if headers is None else headers
        with urlopen(Request(self.url+'/api/jobs',data=self.raw if raw is None else raw,headers=h),timeout=5) as r:
            self.assertEqual(r.status,202);return json.load(r)
    def wait_idle(self):
        end=time.monotonic()+8
        while self.server.workspace.active and time.monotonic()<end:time.sleep(.03)
        self.assertIsNone(self.server.workspace.active)
    def finish(self,name='test.png'):
        job=self.post(name=name);self.wait_idle();return json.loads(self.get('/api/jobs/'+job['id']))
    def test_success_and_exports(self):
        d=self.finish();self.assertEqual(d['status'],'complete');self.assertEqual(len(d['completed']),5);self.assertEqual(d['nodes'],2)
        self.assertIn('Fixture digital',self.get('/api/jobs/'+d['id']+'/files/digital_simulation.html').decode());self.assertIn('pipeline.log',d['files']);self.assertEqual(len(json.loads(self.get('/api/jobs'))),1)
    def test_blocked(self):
        d=self.finish('blocked.png');self.assertEqual(d['status'],'blocked');self.assertEqual(d['completed'],['recognition','connectivity']);self.assertNotIn('digital_simulation.html',d['files']);self.assertTrue(d['errors'])
    def test_partial(self):
        d=self.finish('partial.png');self.assertEqual(d['status'],'partial');self.assertIn('digital_simulation.html',d['files']);self.assertNotIn('visual_simulation.html',d['files'])
    def test_bad_image(self):
        with self.assertRaises(HTTPError) as e:self.post(raw=b'not an image')
        self.assertEqual(e.exception.code,400)
    def test_missing_upload_header(self):
        with self.assertRaises(HTTPError) as e:self.post(headers={})
        self.assertEqual(e.exception.code,403)
    def test_cross_origin(self):
        with self.assertRaises(HTTPError) as e:self.post(headers={'X-InkCircuit-Upload':'1','Origin':'https://other.invalid'})
        self.assertEqual(e.exception.code,403)
    def test_path_allowlist(self):
        d=self.finish();
        with self.assertRaises(HTTPError) as e:self.get('/api/jobs/'+d['id']+'/files/job.json')
        self.assertEqual(e.exception.code,404)
    def test_repeated_upload_isolation(self):
        first=self.finish();second=self.finish();self.assertNotEqual(first['id'],second['id']);self.assertEqual(len(json.loads(self.get('/api/jobs'))),2)
    def test_missing_resources(self):
        self.assertFalse(Workspace(self.root).health()['ready'])
    def test_static_ui(self):
        self.assertIn(b'InkCircuit',self.get('/'));self.assertIn(b'function start()',self.get('/app.js'))
    def test_restart_marks_interrupted(self):
        p=self.server.workspace.jobs/('a'*32);p.mkdir();save(p/'job.json',{'id':'a'*32,'status':'running'})
        self.assertEqual(Workspace(self.root).get('a'*32)['status'],'failed')

if __name__=='__main__':unittest.main()
