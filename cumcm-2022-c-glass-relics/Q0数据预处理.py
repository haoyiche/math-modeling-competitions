import pandas as pd
df = pd.read_excel('表单二.xlsx')
df = df.drop('文物采样点',axis=1)
print(df.head())
df = df.fillna(0)
print(df)
# df.to_excel('表单二清洗后未归一化结果.xlsx')

#进行数据归一化
df = (df-df.min())/(df.max()-df.min())
print(df)

# df.to_excel('表单二清洗后归一化结果.xlsx')

#表单三清洗和归一化结果
df2 = pd.read_excel('表单三.xlsx')
df2 = df2.drop(['文物编号','表面风化'],axis = 1)
print(df2.head())
df2 = df2.fillna(0)
print(df2)
# df2.to_excel('表单三清洗后未归一化结果.xlsx')

#进行数据归一化
df2 = (df2-df2.min())/(df2.max()-df2.min())
print(df2)
# df2.to_excel('表单三清洗后归一化结果.xlsx')