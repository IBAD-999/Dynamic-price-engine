# import necessary libraries
import pandas as pd #data manipulation
import numpy as np #numerical operations

#FAKE DATA GENERATION
date_range = pd.date_range(start='2023-01-01', end='2024-12-31', freq='D')
# 'D' ,means daily

#Apney product kay SKU's ki list
skus = [
    {'sku_id':'123','category':'Electronic','base_price':50},
    {'sku_id':'456','category':'fashion','base_price':120},
    {'sku_id':'789','category':'home','base_price':80},
]

# Step 4: Empty DataFrame banayo jisme data store hoga
all_data = []

# Har SKU ke liye, har date par data generate karo
for sku in skus:
    sku_id = sku['sku_id'] #SKU ID ISLIYA BANAYA HAI TAKI HAR PRODUCT KO ALAG ALAG TRACK KAR SAKO
    base_price = sku['base_price'] #BASE PRICE WO PRODUCT KI ASAL PRICE HAI

    for date in date_range:
        # Yahan hum fake demand aur prices generate karenge
        # Real world mein yeh values aapko asal data se milengi
        
        # 1. Base Demand (kisi bhi din normally kitni sales hoti hain)
        base_demand = np.random.randint(1000,2000)

        # 2. Weekend par demand badh jati hai (20% zyada)
        days_of_week = date.dayofweek
        if days_of_week >= 5: # Saturday (5) and Sunday (6)
            base_demand = int(base_demand*1.2)

         # Maan lo 25 December ko demand double ho jati hai
        if date.month == 12 and date.day == 25:
            base_demand = base_demand * 2 #demand is doubled
        
        #apni price - variation ko bhi consider karte hain
        our_price = base_price * np.random.uniform(0.9,1.1) #10% variation
        our_price = round(our_price,2) #iska faiyda ya hai ki price 2 decimal places tak hi rahegi

        # Saari information ek dictionary mein daalo
        row = {
            'date':date.strftime('%Y-%m-%d'),
            'sku_id':sku_id,
            'category':sku['category'],
            'base_price':base_price,
            'our_price':our_price,
            'demand':base_demand
        }

        all_data.append(row) #append the row to all_data list

# Step 5: Convert the list of dictionaries to a DataFrame
sales_df = pd.DataFrame(all_data)
print(sales_df.head())
print(f"Total rows: {len(sales_df)}")

# Step 6: Is data ko CSV file mein save kar lo
sales_df.to_csv('sales_data.csv', index= False) #index=False ka matlab hai ki row numbers file mein nahi jayenge
print("Sales data saved to sales_data.csv")