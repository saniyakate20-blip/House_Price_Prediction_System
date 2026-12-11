import pandas as pd
df = pd.read_csv(r"D:\Machine Leraning\home price prediction\house_price_500_rows.csv")
# print(df.head())
# print(df.info())
print(df["Parking"].unique())
