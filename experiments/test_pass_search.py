import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import pass_search as ps


class SearchTests(unittest.TestCase):
    def test_memory_override_is_local(self):
        self.assertEqual(ps.ar.Guard().check(1,50,True,1,.99),'pause')
        guard=ps.SearchGuard()
        self.assertEqual(guard.check(1,50,True,1,.99),'go')
        self.assertEqual(guard.check(2,50,False,1,.99),'pause')
        self.assertEqual(guard.check(3,87,True,1,.99),'pause')
        self.assertEqual(guard.check(4,75,True,1,.99),'pause')
        self.assertEqual(guard.check(184,75,True,1,.99),'go')

    def test_repeatable_unique(self):
        history=[]
        for i in range(100):
            x=ps.propose(i,history)
            self.assertEqual(x,ps.propose(i,history))
            self.assertNotIn(x,[entry['params'] for entry in history])
            self.assertTrue(all(lo<=v<=hi for (lo,hi),v in zip(ps.limits,x)))
            history.append(dict(params=x,fitness=i))

    def test_gate(self):
        a=dict(walk=.2,success=.1,flight=.3)
        b=dict(walk=.5,success=.2,flight=.3)
        self.assertTrue(ps.qualify(a,b))
        for change in [dict(walk=.49),dict(success=.1),dict(flight=.2)]:
            self.assertFalse(ps.qualify(a,dict(b,**change)))

    def test_partial(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'result.csv'
            path.write_text('trial,mode,walkIn\n0,brain,0\n')
            with self.assertRaises(ValueError): ps.read_trials(path,16)


if __name__=='__main__': unittest.main()
