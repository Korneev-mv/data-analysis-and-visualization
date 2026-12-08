import unittest
import numpy as np
import pandas as pd
from analysis_core import metrics,threshold_sweep,local_shap,card_level_shap,rule_evidence,sigmoid

class TestCore(unittest.TestCase):
    def test_course_confusion(self):
        # Synthetic rows reproducing the lecturer's published aggregate, NOT raw data.
        d=pd.DataFrame({'y':[1]*1666+[0]*14173+[-1,np.nan], 'y_pred_proba':[.3]*1331+[.1]*335+[.3]*2563+[.1]*11610+[.9,.9]})
        m=metrics(d,.18)
        self.assertEqual([m[k] for k in ['TP','FN','FP','TN']],[1331,335,2563,11610]);self.assertAlmostEqual(m['miss_rate'],335/1666)
        sw=threshold_sweep(d,[0,.18,.3,.31,1]);self.assertEqual(sw.loc[1,'FN'],335);self.assertEqual(sw.loc[2,'TP'],1331);self.assertEqual(sw.loc[3,'TP'],0);self.assertTrue(sw.miss_rate.is_monotonic_increasing)
    def test_empty(self):
        d=pd.DataFrame({'y':[-1],'y_pred_proba':[.5]});self.assertTrue(np.isnan(metrics(d,.18)['recall']))
    def test_shap_tail(self):
        d=pd.DataFrame({'source_column':[str(i) for i in range(73)],'shap':np.linspace(-.1,.2,73),'base':-8.8,'scale':'log_odds'})
        head,base,z,p=local_shap(d);self.assertEqual(len(head),11);self.assertAlmostEqual(head.sum()+base,z);self.assertAlmostEqual(p,1/(1+np.exp(-z)))
    def test_join(self):
        d=pd.DataFrame({'entity_id':['42']*73,'model':['m']*73,'source_column':[str(i) for i in range(73)],'shap':[.1]*73,'base':-8.8,'scale':'log_odds'})
        c=pd.DataFrame({'EntityId':['42'],'y':[1],'rule':['r'],'criticality':['high']});s=pd.DataFrame({'entity_id':['42'],'model':['m'],'score':[float(sigmoid(-8.8+7.3))],'y_pred':[1]})
        r=card_level_shap(d,c,s);self.assertTrue(r.valid_shap.iloc[0]);self.assertEqual(r.outcome.iloc[0],'TP')
        with self.assertRaises(ValueError):card_level_shap(d,c,pd.concat([s,s.assign(score=.3)]))
if __name__=='__main__':unittest.main()
