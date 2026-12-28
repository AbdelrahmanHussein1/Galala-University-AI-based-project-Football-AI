import unittest
from arena_runner import Guard,validate

class Safety(unittest.TestCase):
    def test_hot(self):
        g=Guard()
        self.assertEqual(g.check(0,85,True,5,.5),'go')
        self.assertEqual(g.check(60,85,True,5,.5),'pause')
        self.assertEqual(g.check(61,77,True,5,.5),'pause')
        self.assertEqual(g.check(241,77,True,5,.5),'go')
        self.assertEqual(g.check(242,87,True,5,.5),'pause')
        g.check(243,70,True,5,.5)
        g.check(424,70,True,5,.5)
        self.assertEqual(g.check(425,87,True,5,.5),'stop')
    def test_memory_power(self):
        for free,commit,ac,result in [(2,.6,True,'restart'),(1,.6,True,'pause'),(4,.91,True,'restart'),(4,.6,False,'pause')]:
            self.assertEqual(Guard().check(0,60,ac,free,commit),result)
    def test_invalid(self):
        self.assertFalse(validate(dict(schemaVersion=1),'x','base',1,180))
        self.assertFalse(validate(dict(schemaVersion=2,label='wrong'),'x','base',1,180))

class Recovery(unittest.TestCase):
    def test_unavailable_sensor(self):
        from unittest.mock import patch
        import arena_runner as ar
        with patch.object(ar,'read_sensors',side_effect=OSError()), self.assertRaises(ar.Halt):
            ar.monitor(None,ar.Guard())

    def test_resume_validated_only(self):
        import arena_runner as ar
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        sample=dict(seconds=180,play=dict(openPlayAttempts=1,openPlayCompleted=0,kickOffAttempts=1),
                    kicks=2,kicksTouched=2,falls=0,dropBalls=1)
        with tempfile.TemporaryDirectory() as d, patch.object(ar,'OUT',Path(d)), patch.object(ar,'REPORT',Path(d)), \
             patch.object(ar,'fingerprint',return_value={}), patch('arena_summary.summarize'), patch.object(ar,'restart') as restart:
            calls=[]
            def simulate(folder,guard,label,arm,n,seconds,record):
                calls.append(arm)
                if arm=='both' and len(calls)<4: raise RuntimeError('interrupted')
                report=dict(label=label,configuration=arm,schemaVersion=2,matches=2,matchSeconds=180,timeScale=4,
                    kickModel='/'+ar.default_kick()+'.onnx',walkModel='/'+ar.default_walk()+'.onnx',perMatch=[sample]*2,
                    openPlayAttempts=2,openPlayCompleted=0,kickOffAttempts=2,kicks=4,kicksTouched=4,falls=0,dropBalls=2)
                (Path(d)/(label+'_eval.json')).write_text(json.dumps(report))
            args=['test','base','both','--matches','2']
            with patch.object(ar,'block',side_effect=simulate):
                with self.assertRaises(RuntimeError): ar.main(args)
                restart.assert_called_once()
                ar.main(args)
                self.assertEqual(calls,['base','both','both','both'])
                (Path(d)/'test/arena_test_b0_a0.json').write_text('{}')
                with self.assertRaises(ar.Halt): ar.main(args)
                with self.assertRaises(ar.Halt): ar.main(['test','base','edge','--matches','2'])

    def test_matched_seeds(self):
        from arena_runner import scenario_seed,check_starts,Halt
        a=scenario_seed("screen",0)
        self.assertEqual(a,scenario_seed("screen",0))
        self.assertNotEqual(a,scenario_seed("screen_confirm",0))
        self.assertGreater(scenario_seed("screen",1),a+12)
        rows=[dict(scenarioSeed=a+i,defenderOffset=i*.1) for i in range(2)]
        check_starts(dict(perMatch=rows),a,2)
        with self.assertRaises(Halt): check_starts(dict(perMatch=rows*2),a,4)
        rows[1]['defenderOffset']=0
        with self.assertRaises(Halt): check_starts(dict(perMatch=rows),a,2)

    def test_paired_bootstrap_and_mismatched_starts(self):
        import json,tempfile
        from pathlib import Path
        from arena_summary import summarize
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch('builtins.print'):
            folder=Path(tmp)
            config=dict(id="paired",block=2,matches=2,seconds=180,seed=100,arms=['base','escape'],
                        jobs=[[0,0,'base'],[0,1,'escape']])
            (folder/'manifest.json').write_text(json.dumps(config))
            for arm,setting in enumerate(config['arms']):
                rows=[]
                for n in range(2):
                    play=dict(openPlayAttempts=1,openPlayCompleted=0,stalls=1,circlingSeconds=2,
                        turnovers=1,giveAndGo=0,interceptions=0,openLanes=1,laneChecks=2,
                        stationaryExcess=10*n+2-arm,stationaryEpisodes=1,longestStationary=10*n+8-arm)
                    rows.append(dict(whiteGoals=1,redGoals=2,kicks=3,kicksTouched=3,kickScoreSum=2,
                        shots=2,shotsOnTarget=1,falls=0,playerMinutes=12,dropBalls=n,play=play,
                        scenarioSeed=100+n,defenderOffset=.1*n))
                path=folder/f'arena_paired_b0_a{arm}.json'
                path.write_text(json.dumps(dict(configuration=setting,perMatch=rows)))
            summarize(folder)
            result=json.loads((folder/'summary.json').read_text())
            self.assertEqual(result['difference_low_high']['1']['stationary'],[-1,-1,-1])
            rows[1]['scenarioSeed']=105
            path.write_text(json.dumps(dict(configuration=setting,perMatch=rows)))
            with self.assertRaises(ValueError): summarize(folder)

    def test_pure_and_mixed(self):
        from arena_tournament import solve
        self.assertIn((0,0),solve([[0,1,1],[-1,0,0],[-1,0,0]])['pure'])
        self.assertEqual(solve([[0,1,-1],[-1,0,1],[1,-1,0]])['distribution'],[1/3]*3)

if __name__=='__main__' : unittest.main()
