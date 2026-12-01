# %%在生成文件的九个目录下运行,一共运行3*3=9次代码，生成5d5p,5d20p...
# 其中生成5d20p的目录：worrrrk/new_model_res/D5L2F53S11D11MP21F53S11D11MP21C64/5d20p-lr1E-04-dp0.50-maTrue-vbTrue-monthlyTrained-noDelayedReturn/ensem_res

import pandas as pd
import os
from glob import glob

dfs = []
for year in range(2001, 2024):
    filename = f'ensem5_res_{year}.csv'

    if os.path.exists(filename):
        df = pd.read_csv(filename)
        df['Year'] = year
        dfs.append(df)
    else:
        print(f"Warning: File {filename} does not exist and will be skipped.")


if dfs:
    combined_df = pd.concat(dfs, ignore_index=True)
else:
    print("No files were found or loaded.")
    combined_df = pd.DataFrame()


output_filename = 'adap.csv'
combined_df.to_csv(output_filename, index=False)

print(f"Combined CSV files into {output_filename}")

# %%


