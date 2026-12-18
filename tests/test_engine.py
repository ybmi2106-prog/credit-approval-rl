import unittest
import numpy as np
from engine import make_env,update,train,evaluate,decision,monitor,stability
class EngineTests(unittest.TestCase):
 def test_official_environment(self):
  env=make_env()
  try:
   self.assertEqual(env.spec.id,'Blackjack-v1')
   s,_=env.reset(seed=42)
   self.assertTrue(env.observation_space.contains(s))
   s,r,done,tr,_=env.step(0)
   self.assertTrue(done);self.assertFalse(tr);self.assertIn(r,(-1.,0.,1.))
  finally:env.close()
 def test_terminal_update(self):
  q=np.zeros((32,11,2,2));s=(18,6,0);ns=(20,6,0);q[ns]=1
  update(q,s,0,-1,ns,True);self.assertAlmostEqual(q[s+(0,)],-.1)
 def test_nonterminal_update(self):
  q=np.zeros((32,11,2,2));s=(14,6,0);ns=(18,6,0);q[ns]=[.2,.6]
  update(q,s,1,0,ns,False);self.assertAlmostEqual(q[s+(1,)],.06)
 def test_repeatable(self):
  q1,v1,h1=train(100,42);q2,v2,h2=train(100,42)
  np.testing.assert_array_equal(q1,q2);np.testing.assert_array_equal(v1,v2);np.testing.assert_array_equal(h1,h2)
 def test_evaluation_accounting(self):
  m=evaluate(lambda s,r:r.integers(2),100,1024)
  self.assertEqual(m['wins']+m['draws']+m['losses'],100)
  self.assertAlmostEqual(m['mean_reward'],(m['wins']-m['losses'])/100)
  self.assertLessEqual(m['bust_rate'],m['loss_rate'])
 def test_guards(self):
  q=np.zeros((32,11,2,2));v=np.zeros_like(q);s=(18,6,0);q[s+(1,)]=1
  self.assertEqual(decision(q,v,s),(0,'low_support_review'));v[s]=10
  self.assertEqual(decision(q,v,s),(1,'learned_policy'))
  self.assertEqual(decision(q,v,s,opt_out=True),(0,'opt_out'))
  self.assertEqual(decision(q,v,s,cap_reached=True),(0,'exposure_cap'))
  self.assertEqual(decision(q,v,(22,6,0)),(0,'invalid_state'))
 def test_monitoring(self):
  ref=dict(episodes=1000,bust_rate=.25,mean_reward=-.05,win_rate=.42)
  self.assertEqual(monitor(ref,ref,1),'normal')
  self.assertEqual(monitor(dict(ref,bust_rate=.32),ref,1),'pause_and_review')
  self.assertEqual(monitor(dict(ref,win_rate=.30),ref,1),'investigate_retraining')
  self.assertEqual(monitor(ref,ref,.85),'investigate_retraining')
  self.assertEqual(monitor(dict(ref,episodes=999),ref,1),'insufficient_feedback')
 def test_stability(self):
  q=np.zeros((32,11,2,2));q2=q.copy();s=(18,6,0);s2=(12,6,0);q2[s+(1,)]=1
  self.assertEqual(stability(q,q2,[s,s2]),.5)
if __name__=='__main__':unittest.main()
