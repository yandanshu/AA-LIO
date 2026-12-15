"""Shared whole-bag split for tunnel classification and segmentation."""
VALIDATION_SEQUENCES=frozenset({'GEODE_03','HK_et3','HK_ht3','HK_wt3'})
GEODE_SEQUENCES=frozenset({'01','02','03'})
HK_SEQUENCES=frozenset({'at1','ct1','ct2','ct3','et1','et2','et3','et4','ht1','ht2','ht3','wt1','wt2','wt3'})
ALL_SEQUENCES=frozenset({'GEODE_'+s for s in GEODE_SEQUENCES}|{'HK_'+s for s in HK_SEQUENCES})
def split_for(name):return 'val' if name in VALIDATION_SEQUENCES else 'train'
