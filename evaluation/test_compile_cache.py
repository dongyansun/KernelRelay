"""CPU-only integrity checks for the compilation cache; no GPU/model calls."""
import importlib.util,json,os,pathlib,sys,tempfile,unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
spec=importlib.util.spec_from_file_location('kernelrelay_eval_cache',pathlib.Path(__file__).with_name('evaluate.py'))
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
class CompileCacheTest(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.tmp.name);self.old=e.ROOT;e.ROOT=self.root
  self.source=self.root/'source.cu';self.source.write_text('extern "C" void launch() {}\n')
  self.driver=self.root/'driver.cu';self.driver.write_text('int main() {return 0;}\n')
  self.compiler=self.root/'nvcc';self.version=self.root/'version';self.version.write_text('fake-nvcc-1')
  self.count=self.root/'calls'
  self.compiler.write_text('#!'+sys.executable+'\n'+f'''import sys,pathlib,os
root=pathlib.Path({str(self.root)!r})
if '--version' in sys.argv:
 print((root/'version').read_text());sys.exit(0)
with (root/'calls').open('a') as f:f.write('compile\\n')
p=pathlib.Path(sys.argv[sys.argv.index('-o')+1]);p.write_bytes(b'fake-executable');p.chmod(0o755)
print('ptxas info : Used 12 registers',file=sys.stderr)
''');self.compiler.chmod(0o755)
 def tearDown(self):e.ROOT=self.old;self.tmp.cleanup()
 def compile(self,name='out',source=None):
  d=self.root/name;d.mkdir();r={};code,log=e.compile_candidate(source or self.source,self.driver,d/'kernel',str(self.compiler),30,r);self.assertEqual(code,0);return r
 def test_same_content_reuses_and_keeps_compile_log(self):
  a=self.compile('a');copy=self.root/'renamed.cu';copy.write_bytes(self.source.read_bytes());b=self.compile('b',copy)
  self.assertEqual(a['compile_invocations'],1);self.assertFalse(a['cache_hit'])
  self.assertEqual(b['compile_invocations'],0);self.assertTrue(b['cache_hit']);self.assertEqual(b['compile_seconds'],0)
  self.assertEqual(self.count.read_text().count('compile'),1);self.assertTrue((pathlib.Path(b['compile_cache_path'])/'compile.log').exists())
 def test_driver_and_compiler_identity_invalidate(self):
  a=self.compile('a');self.driver.write_text('int main(){return 1;}');b=self.compile('b');self.version.write_text('fake-nvcc-2');c=self.compile('c')
  self.assertEqual(len({x['compile_cache_key'] for x in [a,b,c]}),3)
  self.assertEqual(self.count.read_text().count('compile'),3)
 def test_corrupt_binary_rebuilds(self):
  a=self.compile('a');(pathlib.Path(a['compile_cache_path'])/'kernel').write_bytes(b'tampered');b=self.compile('b')
  self.assertFalse(b['cache_hit']);self.assertEqual(b['compile_invocations'],1)
 def test_concurrent_identical_builds_compile_once(self):
  with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(self.compile,['a','b']))
  self.assertEqual(sum(x['compile_invocations'] for x in results),1);self.assertEqual(self.count.read_text().count('compile'),1)
 def test_run_namespace_isolates_identical_code_and_hashes_paths(self):
  with patch.dict(os.environ,{'KERNELRELAY_COMPILE_CACHE_NAMESPACE':'run-one'}):a=self.compile('a')
  with patch.dict(os.environ,{'KERNELRELAY_COMPILE_CACHE_NAMESPACE':'../run-two'}):b=self.compile('b');c=self.compile('c')
  self.assertFalse(a['cache_hit']);self.assertFalse(b['cache_hit']);self.assertTrue(c['cache_hit'])
  self.assertNotEqual(a['compile_cache_namespace'],b['compile_cache_namespace'])
  self.assertNotIn('/',b['compile_cache_namespace']);self.assertNotIn('..',b['compile_cache_namespace'])
  self.assertEqual(self.count.read_text().count('compile'),2)
 def test_source_relative_include_disables_cache(self):
  self.source.write_text('#include "custom.h"\n');a=self.compile('a');b=self.compile('b')
  self.assertFalse(a['cache_hit']);self.assertFalse(b['cache_hit']);self.assertIn('compile_cache_disabled_reason',a)
if __name__=='__main__':unittest.main()
