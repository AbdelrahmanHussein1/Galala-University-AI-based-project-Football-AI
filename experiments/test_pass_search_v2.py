import csv
import tempfile
import unittest
from pathlib import Path

import pass_search_v2 as search


class PredictiveSearchTests(unittest.TestCase):
    def test_candidate_generation_is_deterministic_and_bounded(self):
        previous=[]
        for i in range(120):
            values=search.candidate(i,previous)
            self.assertEqual(values,search.candidate(i,previous))
            self.assertTrue(all(lo<=v<=hi for v,(lo,hi) in zip(values,search.RANGES)))
            self.assertNotIn(values,[row['params'] for row in previous])
            previous.append(dict(params=values,score=i/1000))

    def test_walk_strikes_launches_and_receptions_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'drills.csv'
            keys='trial mode walkIn struck outcome duration approachTime pathDistance yawRotation turns orbitSeconds falls'.split()
            with path.open('w',newline='') as stream:
                table=csv.DictWriter(stream,keys)
                table.writeheader()
                for i in range(16):
                    table.writerow(dict(trial=i,mode='brain',walkIn=int(i>=8),struck=int(i>=13),
                        outcome='receiver' if i>=14 else '',duration=3 if i==15 else 5,
                        approachTime=5 if i>=13 else 20,pathDistance=4,yawRotation=45,turns=1,
                        orbitSeconds=2,falls=0))
            metrics=search.parse(path,16)
            self.assertEqual(metrics['walk'],3/8)
            self.assertEqual(metrics['flight'],2/16)
            self.assertEqual(metrics['contact'],2/3)
            self.assertEqual(metrics['receive'],1/16)
            self.assertAlmostEqual(metrics['seconds'],(100+15)/8)
            with self.assertRaises(ValueError):
                search.parse(path,32)

    def test_drill_gate_requires_motion_and_teamwork(self):
        a=dict(walk=.25,receive=.1,seconds=16,circling=2,falls=0,contact=.92)
        b=dict(walk=.5,receive=.3,seconds=12,circling=1,falls=.1,contact=.9)
        self.assertTrue(search.gate(a,b))
        for change in [dict(circling=1.01),dict(walk=.49),dict(receive=.29),dict(seconds=12.01),dict(falls=.11)]:
            self.assertFalse(search.gate(a,dict(b,**change)))


if __name__=='__main__':
    unittest.main()
