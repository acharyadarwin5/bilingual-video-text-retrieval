file_name=r"/home/darwinacharya/Projects/bilingual-video-text-retrieval/dataset/annotated/master_dataset.csv"
import pandas as pd
df=pd.read_csv(file_name)
print(df['ord'])
print(df['ord'].unique())