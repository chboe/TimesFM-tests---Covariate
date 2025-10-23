import pandas as pd
import json

# Read the JSON file
with open('raw_data_2.json', 'r') as f:
    data = json.load(f)

# Convert to DataFrame - the timestamps are keys, so we use orient='index'
df = pd.DataFrame.from_dict(data['df'], orient='index')

# The index now contains the timestamps - let's make it a column
df.index.name = 'timestamp'
df.reset_index(inplace=True)

# Save to CSV
df.to_csv('raw_data_2.csv', index=False)

print("CSV file created successfully!")
print(f"Shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())