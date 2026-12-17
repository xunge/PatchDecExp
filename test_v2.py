import unittest
from score import *
from sft import target_weights,tokenize
from transformers import AutoTokenizer

def measure(g,p,task='B2',done=True):
    return aggregate(row_stats(dict(gold=g),dict(task=task,answers=[dict(text=p,complete=done)])))

class Metrics(unittest.TestCase):
    def test_visible_cases(self):
        for split in ('screen','dev_cases','test_cases'):
            for r in read('data/'+split+'.jsonl'):
                self.assertEqual(visible_data(r['x'],r['y']),(r['x'],r['y']))
    def test_b4(self):
        for s in read('data/mini.jsonl'):
            self.assertEqual(apply_script(scripted(s['gold'])),s['gold'])
        for edits in ['[[2,0,[]]]','[[-1,0,[]]]','[[0,1,[]],[0,0,[]]]']:
            with self.assertRaises(ValueError):apply_script('x\n@@EDITS@@\n'+edits)
    def test_payload(self):
        x,y=visible_data('mov str8\n# str8 string="str9"','lea str2\nmov str8')
        self.assertEqual(x,'mov str0\n# str0 string="str9"')
        self.assertEqual(y,'lea str1\nmov str0')
    def test_reverse(self):
        m=measure('-x\n+y','+x\n-y')
        self.assertEqual((m['token_f1'],m['direction'],m['line_f1']),(0,0,0))
    def test_repetition(self):
        m=measure(' a\n+x\n+x',' a\n+x')
        self.assertEqual((m['missed'],m['extra'],m['line_f1']),(1,0,2/3))
        self.assertEqual(measure(' a\n+x',' a\n+x\n+x')['extra'],1)
    def test_location(self):
        m=measure(' a\n+x\n b',' a\n b\n+x')
        self.assertEqual((m['patch_em'],m['position']),(1,0))
    def test_controls(self):
        self.assertEqual(measure(' a','NO_CHANGE','B3')['no_change_acc'],1)
        self.assertEqual(measure(' a',' a\n+x')['fpr'],1)
        self.assertEqual(measure(' a','oops')['invalid_null'],1)
        self.assertEqual(measure(' a\n+x',' a')['fnr'],1)
    def test_invalid(self):
        m=measure(' a\n+x',' a\n+x',done=False)
        self.assertEqual((m['line_f1'],m['partial_line_f1'],m['valid']),(0,1,0))
    def test_alpha(self):
        self.assertEqual(alpha('-var6 = var3\n+var3'),alpha('-var1 = var8\n+var8'))
        self.assertNotEqual(alpha('-var6 = var3\n+var3'),alpha('-var1 = var8\n+var1'))
        self.assertNotEqual(alpha('arg0'),alpha('arg1'))
        self.assertNotEqual(alpha('"var2"'),alpha('"var1"'))
    def test_tokens(self):
        self.assertEqual(target_weights(' a\n+b',[(0,1),(2,4),(4,5)],4),[1,2.5,4])
        t=AutoTokenizer.from_pretrained(BASE)
        ids,n,w=tokenize(t,'test',' x\n-a\n+b',4)
        self.assertEqual((len(ids)-n,ids[-1],w[-1]),(len(w),t.eos_token_id,1.))
        self.assertEqual(t.decode(ids[n:-1]),' x\n-a\n+b')
    def test_holdout(self):
        used=set()
        for part in ('test','validation','dev','train'):
            projects={x['project'] for x in read('data/'+part+'.jsonl')}
            self.assertFalse(used&projects)
            used.update(projects)
    def test_all_mini(self):
        for r in read('data/mini.jsonl'):
            self.assertEqual(encode(*decode(r['gold'])),r['gold'])
            self.assertEqual(bool(changed(r['gold'])),r['kind']=='f')

if __name__=='__main__':unittest.main()
