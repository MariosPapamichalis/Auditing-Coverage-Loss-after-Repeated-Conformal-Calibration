"""Export the same scenario outcomes for the prespecified cohort-block sensitivity."""
import numpy as np
import joblib
from prepare import D,rows,TEST,ENROLL,predict,true_scores,encode
assert (D/'SEAL.json').is_file()
df=rows(TEST).iloc[ENROLL:]
scores=true_scores(predict(joblib.load(D/'models.joblib'),df),df)
np.save(D/'scenario_ids.npy',encode(scores,np.load(D/'grids.npy')))
