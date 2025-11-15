import pandas as pd
import numpy as np
import os 

dir_path= os.getcwd()
seeds = [0,1,2,3,4]
metrics = []

for s in seeds:
    paths = os.path.join(dir_path, f"mnt/data/do1_c4_gp_{s}/metrics.csv")
    print (paths)
    df = pd.read_csv(paths)
    last = df.iloc[-2:-1]
    metrics.append([last.rmse_Qi, last.rmse_Qe, last.rmse_Gamma])

metrics = np.array(metrics)
metrics1= metrics.reshape(metrics.shape[0]*metrics.shape[2],metrics.shape[1] )
print (metrics1.shape)
mean = metrics1.mean(axis=0)
std = metrics1.std(axis=0)

print("Qi/Qe/Gamma RMSE (mean ± std):")
for name, m, s in zip(["Qi","Qe","Gamma"], mean, std):
    print(f"  {name}: {m:.3f} ± {s:.3f}")

