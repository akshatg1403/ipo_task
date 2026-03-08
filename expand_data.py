"""Expand IPO dataset with 2010-2016 (train) and more 2025+2026 (test) data."""

import pandas as pd
import io

# ── 2010 data (only rows with complete data) ──
data_2010 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Punjab & Sind Bank,2010-12-30,120,144,127.15,5.96,470.82,50.37,2010
Ravikumar Distilleries Ltd.,2010-12-27,64,72,80.05,25.08,73.6,2.12,2010
A2Z Maintenance & Engineering Services Ltd.,2010-12-23,400,500,328.55,-17.86,776.25,1.01,2010
MOIL Ltd.,2010-12-15,375,565,465.05,24.01,1237.51,56.16,2010
Shipping Corp.of India Ltd.,2010-12-15,140,138,132.6,-5.29,1164.90,4.8,2010
RPP Infra Projects Ltd.,2010-12-06,75,75,68.9,-8.13,48.75,2.38,2010
Power Grid Corp.of India Ltd.,2010-11-25,90,95,96.55,7.28,7442.34,14.84,2010
Gravita India Ltd.,2010-11-16,125,201.1,209.7,67.76,45,42.24,2010
Coal India Ltd.,2010-11-04,245,291,342.55,39.82,15199.44,15.2,2010
Prestige Estates Projects Ltd.,2010-10-27,183,190,193.15,5.55,1200,2.19,2010
Gyscoal Alloys Ltd.,2010-10-27,71,75.15,81.65,15.00,54.67,8.54,2010
Oberoi Realty Ltd.,2010-10-20,260,271.1,282.9,8.81,1028.61,10.12,2010
Commercial Engineers & Body Builders Co.Ltd.,2010-10-18,127,119,112.9,-11.10,172.41,2.1,2010
Ashoka Buildcon Ltd.,2010-10-14,324,342,330.75,2.08,225,14.65,2010
Sea TV Network Ltd.,2010-10-14,100,120,106,6.00,50.2,10.51,2010
Bedmutha Industries Ltd.,2010-10-14,102,113.5,179.15,75.64,91.84,7.61,2010
VA Tech Wabag Ltd.,2010-10-13,1310,1500,1707.95,30.38,472.59,30.79,2010
Cantabil Retail India Ltd.,2010-10-12,135,114.7,105,-22.22,105,1.8,2010
Gallantt Ispat Ltd.,2010-10-11,50,52,81.05,62.10,33.50,1.66,2010
Ramky Infrastructure Ltd.,2010-10-08,450,471.55,387.4,-13.91,530,2.67,2010
Orient Green Power Co.Ltd.,2010-10-08,47,45.7,44.7,-4.89,900,1.06,2010
Eros International Media Ltd.,2010-10-06,175,205.45,190.25,8.71,350,24.52,2010
Career Point Infosystems Ltd.,2010-10-06,310,461.1,628.15,102.63,115,41.24,2010
Microsec Financial Services Ltd.,2010-10-05,118,130,111.35,-5.64,147.5,11.99,2010
Indosolar Ltd.,2010-09-29,29,29.5,23.7,-18.28,357,1.43,2010
Gujarat Pipavav Port Ltd.,2010-09-09,46,56.1,54.05,17.50,553.85,18.32,2010
Prakash Steelage Ltd.,2010-08-25,110,122,185.35,68.50,68.75,4.18,2010
Bajaj Corp Ltd.,2010-08-18,660,760,758.75,14.96,297,15.12,2010
Engineers India Ltd.,2010-08-12,290,315.4,320.95,10.67,959.65,13.35,2010
Hindustan Media Ventures Ltd.,2010-07-21,166,177.95,188.95,13.83,270,4.76,2010
Parabolic Drugs Ltd.,2010-07-01,75,75,64.85,-13.53,200,1.03,2010
Jaypee Infratech Ltd.,2010-05-21,102,98,91.45,-10.34,2257.61,1.19,2010
SJVN Ltd.,2010-05-20,26,27.1,25.1,-3.46,1062.74,6.51,2010
Tarapur Transformers Ltd.,2010-05-18,75,75,57.4,-23.47,63.75,1.65,2010
Talwalkars Better value Fitness Ltd.,2010-05-10,128,147.95,163.15,27.46,77.44,28.21,2010"""

# ── 2011 data ──
data_2011 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Indo Thai Securities Ltd.,2011-11-02,74,76,23.15,-68.72,29.6,1.15,2011
M & B Switchgears Ltd.,2011-10-20,186,190,318.4,71.18,93.0,1.52,2011
Flexituff International Ltd.,2011-10-19,155,156.9,165.55,6.81,104.63,1.03,2011
Onelife Capital Advisors Ltd.,2011-10-17,110,110,145.95,32.68,36.85,1.49,2011
Tijaria Polypipes Ltd.,2011-10-14,60,61,18.6,-69.0,60.0,1.2,2011
RDB Rasayans Ltd.,2011-10-07,79,85,26.5,-66.46,35.55,1.44,2011
Prakash Constrowell Ltd.,2011-10-04,138,147.2,230,66.67,60.0,2.31,2011
PG Electroplast Ltd.,2011-09-26,210,215,415.3,97.76,120.65,1.33,2011
Vaswani Industries Ltd.,2011-09-20,49,33.7,18.4,-62.45,49.0,1.45,2011
TD Power Systems Ltd.,2011-09-08,256,260,275.25,7.52,227.0,2.72,2011
Brooks Laboratories Ltd.,2011-09-05,100,100,61.5,-38.5,63.0,1.77,2011
Tree House Education & Accessories Ltd.,2011-08-26,135,132,117.6,-12.89,112.06,1.72,2011
L&T Finance Holdings Ltd.,2011-08-12,52,53.85,50.05,-3.75,1245.0,4.77,2011
Inventure Growth & Securities Ltd.,2011-08-04,117,117,206.75,76.71,81.9,4.53,2011
Bharatiya Global Infomedia Ltd.,2011-07-28,82,81.9,29.9,-63.54,55.1,1.47,2011
Readymade Steel India Ltd.,2011-07-13,108,115,66.45,-38.47,34.75,1.91,2011
Rushil Decor Ltd.,2011-07-07,72,74.5,119.5,65.97,38.88,2.55,2011
VMS Industries Ltd.,2011-06-14,40,43.95,28.5,-28.75,25.75,1.47,2011
Power Finance Corp. Ltd.,2011-05-27,203,196,199.5,-1.72,4578.2,4.31,2011
Sanghvi Forging & Engineering Ltd.,2011-05-23,85,88,112,31.76,36.9,1.26,2011
Muthoot Finance Ltd.,2011-05-06,175,196.6,175.9,0.51,901.25,20.95,2011
PTC India Financial Services Ltd.,2011-03-30,28,26.75,24.9,-11.07,433.48,1.51,2011
Lovable Lingerie Ltd.,2011-03-24,205,240,249.55,21.73,93.28,30.1,2011
Fineotex Chemical Ltd.,2011-03-11,70,80,140.9,101.29,29.48,1.49,2011
Omkar Speciality Chemicals Ltd.,2011-02-10,98,92,46.45,-52.6,79.38,4.42,2011
Tata Steel Ltd.,2011-02-02,610,631.1,626.25,2.66,3477.0,5.31,2011
Shekhawati Poly-Yarn Ltd.,2011-01-12,30,50,47.5,58.33,36.03,6.8,2011"""

# ── 2012 data ──
data_2012 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Bharti Infratel Ltd.,2012-12-28,220,200,191.65,-12.89,4172.76,1.26,2012
PC Jeweller Ltd.,2012-12-27,135,137,149.2,10.52,601.31,5.98,2012
Credit Analysis & Research Ltd.,2012-12-26,750,940,922.55,23.01,539.98,34.11,2012
Speciality Restaurants Ltd.,2012-05-30,150,152,159.6,6.4,176.09,2.44,2012
Tribhovandas Bhimji Zaveri Ltd.,2012-05-09,120,115.05,111,-7.5,200,1.17,2012
National Buildings Construction Corp. Ltd.,2012-04-12,106,101,96.95,-8.54,124.97,4.85,2012
MT Educare Ltd.,2012-04-12,80,86.05,90.35,12.94,99,4.42,2012
Olympic Cards Ltd.,2012-03-28,30,29.95,28.5,-5,23.37,1.0,2012
Multi Commodity Exchange of India Ltd.,2012-03-09,1032,1408,1296.7,25.65,663.31,45.68,2012"""

# ── 2013 data ──
data_2013 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Power Grid Corp.of India Ltd.,2013-12-19,90,97.5,99.25,10.28,6958.64,6.72,2013
Just Dial Ltd.,2013-06-05,530,590,612.35,15.54,919.14,9.07,2013
Repco Home Finance Ltd.,2013-04-01,172,159.95,161.8,-5.93,270.23,1.69,2013
V-Mart Retail Ltd.,2013-02-20,210,214,203.3,-3.19,94.42,1.21,2013"""

# ── 2014 data ──
data_2014 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Monte Carlo Fashions Ltd.,2014-12-19,645,584,567.3,-12.05,350.43,5.7,2014
Shemaroo Entertainment Ltd.,2014-10-01,170,180,171,0.59,120.00,5.91,2014
Sharda Cropchem Ltd.,2014-09-23,156,260,230.95,48.04,351.86,51.17,2014
Snowman Logistics Ltd.,2014-09-12,47,76,79.8,69.79,197.43,46.32,2014
Wonderla Holidays Ltd.,2014-09-05,125,160,157.8,26.24,181.26,32.42,2014
Engineers India Ltd.,2014-02-28,150,151.4,147.25,-1.83,497.32,2.80,2014"""

# ── 2015 data ──
data_2015 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Alkem Laboratories Ltd.,2015-12-23,1050,1380,1381.7,31.59,1347.76,30.85,2015
Dr.Lal PathLabs Ltd.,2015-12-23,550,720,825,50,631.91,23.67,2015
S H Kelkar & Co.Ltd.,2015-11-16,180,223.7,209.85,16.58,508.17,19.74,2015
InterGlobe Aviation Ltd.,2015-11-10,765,855.8,877.25,14.67,3017.14,4.94,2015
Coffee Day Enterprises Ltd.,2015-11-02,328,317,271,-17.38,1150,1.63,2015
Prabhat Dairy Ltd.,2015-09-21,115,113,115.95,0.83,356.19,0.98,2015
Sadbhav Infrastructure Project Ltd.,2015-09-16,103,111,106.2,3.11,491.66,1.76,2015
Pennar Engineered Building Systems Ltd.,2015-09-10,178,177.95,169.5,-4.78,156.19,1.18,2015
Shree Pushkar Chemicals & Fertilisers Ltd.,2015-09-10,65,60.05,63.05,-3,70,1.39,2015
Navkar Corp.Ltd.,2015-09-09,155,152,166.85,7.65,600,2.29,2015
Power Mech Projects Ltd.,2015-08-26,640,640,580,-9.38,273.22,26.2,2015
Syngene International Ltd.,2015-08-11,250,295,310.55,24.22,550,23.63,2015
PNC Infratech Ltd.,2015-05-26,378,387,360.5,-4.63,488.44,1.4,2015
UFO Moviez India Ltd.,2015-05-14,625,600,597.3,-4.43,600,1.75,2015
MEP Infrastructure Developers Ltd.,2015-05-06,63,65,58.4,-7.3,324,1.08,2015
VRL Logistics Ltd.,2015-04-30,205,288,294.1,43.46,467.88,52.75,2015
Inox Wind Ltd.,2015-04-09,325,400,438.4,34.89,1020.53,13.81,2015
Adlabs Entertainment Ltd.,2015-04-06,180,162.2,191.5,6.39,374.59,1.09,2015
Ortel Communications Ltd.,2015-03-19,181,160.05,162.25,-10.36,173.65,0.8,2015"""

# ── 2016 data ──
data_2016 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Laurus Labs Ltd.,2016-12-19,428,489.9,480.4,12.24,1330.51,3.49,2016
Sheela Foam Ltd.,2016-12-09,730,860,1032,41.37,509.99,4.15,2016
Varun Beverages Ltd.,2016-11-08,445,430,459.5,3.26,1112.5,1.58,2016
PNB Housing Finance Ltd.,2016-11-07,775,860,891.15,14.99,3000,20.4,2016
Endurance Technologies Ltd.,2016-10-19,472,572,646.9,37.06,1161.73,30.91,2016
HPL Electric & Power Ltd.,2016-10-04,202,190,189.3,-6.29,360.99,6.74,2016
ICICI Prudential Life Insurance Co.Ltd.,2016-09-29,334,330,297.55,-10.91,6056.79,7.88,2016
GNA Axles Ltd.,2016-09-26,207,252,245.05,18.38,130.41,38.08,2016
L&T Technology Services Ltd.,2016-09-23,860,920,869,1.05,894.4,1.97,2016
RBL Bank Ltd.,2016-08-31,225,274.2,299.4,33.07,1212.97,48.95,2016
S.P.Apparels Ltd.,2016-08-12,268,275,288.75,7.74,239.12,2.24,2016
Dilip Buildcon Ltd.,2016-08-11,219,240,251.75,14.95,653.98,15.28,2016
Advanced Enzyme Technologies Ltd.,2016-08-01,896,1210,1178.1,31.48,411.49,81.54,2016
Larsen & Toubro Infotech Ltd.,2016-07-21,710,667,697.6,-1.75,1236.38,8.29,2016
Quess Corp Ltd.,2016-07-12,317,500,503.1,58.71,400,81.43,2016
Mahanagar Gas Ltd.,2016-07-01,421,540,520.3,23.59,1038.88,44.67,2016
Parag Milk Foods Ltd.,2016-05-19,215,217.5,247,14.88,750.54,1.49,2016
Ujjivan Financial Services Ltd.,2016-05-10,210,231.9,231.55,10.26,882.50,28.76,2016
Thyrocare Technologies Ltd.,2016-05-09,446,665,618.8,38.74,479.21,52.27,2016
Equitas Holdings Ltd.,2016-04-21,110,145.1,135.2,22.91,2176.68,12.14,2016
Infibeam Incorporation Ltd.,2016-04-04,432,453,445.75,3.18,449.99,1.31,2016
Bharat Wire Ropes Ltd.,2016-04-01,45,47.25,45.55,1.22,70,1.34,2016
Healthcare Global Enterprises Ltd.,2016-03-30,218,210.2,171,-21.56,649.64,1.31,2016
Quick Heal Technologies Ltd.,2016-02-18,321,305,253.85,-20.92,451.25,8.01,2016
TeamLease Services Ltd.,2016-02-12,850,860,1032,21.41,423.68,38.72,2016
Precision Camshafts Ltd.,2016-02-08,186,165,177.45,-4.6,410.19,1.57,2016
Narayana Hrudayalaya Ltd.,2016-01-06,250,291,336.95,34.78,613.08,6.37,2016"""

# ── More 2025 data (beyond what we already have) ──
data_2025_extra = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Gujarat Kidney & Super Speciality Ltd.,2025-12-30,114,120,104.54,-8.3,250.8,3.42,2025
KSH International Ltd.,2025-12-23,384,370,355,-7.55,626.35,0.98,2025
ICICI Prudential Asset Management Co.Ltd.,2025-12-19,2165,2600,2585.9,19.44,10602.65,28.19,2025
Park Medi World Ltd.,2025-12-17,162,158.8,147.95,-8.67,920,6.25,2025
Nephrocare Health Services Ltd.,2025-12-17,460,490,471.25,2.45,871.05,10.12,2025
Corona Remedies Ltd.,2025-12-15,1062,1470,1438.4,35.44,655.37,101.01,2025
Wakefit Innovations Ltd.,2025-12-15,195,195,192.29,-1.39,1288.89,1.82,2025
Vidya Wires Ltd.,2025-12-10,52,52,53.17,2.25,300,19.99,2025
Aequs Ltd.,2025-12-10,124,140,151.29,22.01,921.81,57.41,2025
Meesho Ltd.,2025-12-10,111,162.5,170.09,53.23,5421.2,45.28,2025
Sudeep Pharma Ltd.,2025-11-28,593,730,774.15,30.55,895,65.56,2025
Excelsoft Technologies Ltd.,2025-11-26,120,135,125.97,4.97,500,31.87,2025
Capillary Technologies India Ltd.,2025-11-21,577,571.9,606.5,5.11,877.5,29.48,2025
Fujiyama Power Systems Ltd.,2025-11-20,228,220,208.44,-8.58,828,1.84,2025
Tenneco Clean Air India Ltd.,2025-11-19,397,505,490.8,23.63,3600,43.47,2025
PhysicsWallah Ltd.,2025-11-18,109,145,155.24,42.42,3480,1.49,2025
Emmvee Photovoltaic Power Ltd.,2025-11-18,217,217,219.4,1.11,2900,1.02,2025
Pine Labs Ltd.,2025-11-14,221,242,250.89,13.52,3900.17,1.81,2025
Billionbrains Garage Ventures Ltd.,2025-11-12,100,112,131.33,31.33,6632.3,10.09,2025
Lenskart Solutions Ltd.,2025-11-10,402,395,403.1,0.27,7278.02,16.01,2025
Studds Accessories Ltd.,2025-11-07,585,565,560.3,-4.22,455.49,51.31,2025
Orkla India Ltd.,2025-11-06,730,750.1,713.65,-2.24,1667.54,34.25,2025
Midwest Ltd.,2025-10-24,1065,1165,1140.5,7.09,451.1,64.34,2025
Canara HSBC Life Insurance Co.Ltd.,2025-10-17,106,106,111.42,5.11,2517.5,1.9,2025
Rubicon Research Ltd.,2025-10-16,485,620,628.2,29.53,1377.68,60.38,2025
Canara Robeco Asset Management Co.Ltd.,2025-10-16,266,280.25,300.45,12.95,1326.13,7.09,2025
Anantam Highways Trust,2025-10-16,100,103,105.37,5.37,400,3.27,2025
LG Electronics India Ltd.,2025-10-14,1140,1710.1,1689.9,48.24,11607.01,38.03,2025
Tata Capital Ltd.,2025-10-13,326,330,330.5,1.38,15511.87,1.65,2025
WeWork India Management Ltd.,2025-10-10,648,650,628.65,-2.99,3000,1.09,2025
Advance Agrolife Ltd.,2025-10-08,100,103.01,105.02,5.02,192.86,39.68,2025
Om Freight Forwarders Ltd.,2025-10-08,135,89.84,89.84,-33.45,122.31,3.58,2025
Glottis Ltd.,2025-10-07,129,84,83.7,-35.12,307,1.95,2025
Fabtech Technologies Ltd.,2025-10-07,191,173.28,180.39,-5.55,230.3,2.01,2025
Pace Digitek Ltd.,2025-10-06,516,515,513.64,-0.46,258,1.89,2025
Trualt Bioenergy Ltd.,2025-10-02,241,257,257.7,7.05,120.5,1.78,2025
Jinkushal Industries Ltd.,2025-09-30,222,212,211.8,-4.49,100,1.68,2025"""

# ── 2026 data ──
data_2026 = """company_name,listing_date,issue_price,listing_open,listing_close,listing_gain_pct,issue_size_cr,subscription_times,year
Omnitech Engineering Ltd.,2026-03-05,227,202,204.93,-9.72,582.99,1.18,2026
PNGS Reva Diamond Jewellery Ltd.,2026-03-04,386,375,411.7,6.66,379.51,1.29,2026
Shree Ram Twistex Ltd.,2026-03-02,104,68,71.4,-31.35,110.24,41.29,2026
Clean Max Enviro Energy Solutions Ltd.,2026-03-02,1053,960,867.5,-17.62,3079.88,1.00,2026
Gaudium IVF & Women Health Ltd.,2026-02-27,79,83,80.26,1.59,165.00,5.23,2026
Aye Finance Ltd.,2026-02-16,129,129,128.91,-0.07,1009.99,1.02,2026
Fractal Analytics Ltd.,2026-02-16,900,876,847.15,-5.87,2833.89,2.01,2026
Shadowfax Technologies Ltd.,2026-01-28,124,112.6,109.98,-11.31,1907.26,2.02,2026
Amagi Media Labs Ltd.,2026-01-21,361,318,348.25,-3.53,1788.61,17.08,2026
Bharat Coking Coal Ltd.,2026-01-19,23,45,40.58,76.43,1068.78,107.48,2026"""


def main():
    # Load existing data
    train_old = pd.read_csv("alpha_eval_tasks/tasks/ipo-listing-prediction/environment/data/train.csv")
    test_old = pd.read_csv("alpha_eval_tasks/tasks/ipo-listing-prediction/tests/data/test.csv")

    print(f"Old train: {len(train_old)} rows, years: {sorted(train_old['year'].unique())}")
    print(f"Old test:  {len(test_old)} rows, years: {sorted(test_old['year'].unique())}")

    # Parse new data
    new_train_dfs = []
    for name, data in [("2010", data_2010), ("2011", data_2011), ("2012", data_2012),
                        ("2013", data_2013), ("2014", data_2014), ("2015", data_2015),
                        ("2016", data_2016)]:
        df = pd.read_csv(io.StringIO(data))
        print(f"  {name}: {len(df)} IPOs")
        new_train_dfs.append(df)

    new_test_dfs = []
    for name, data in [("2025_extra", data_2025_extra), ("2026", data_2026)]:
        df = pd.read_csv(io.StringIO(data))
        print(f"  {name}: {len(df)} IPOs")
        new_test_dfs.append(df)

    # Combine train: old (2017-2022) + new (2010-2016)
    all_new_train = pd.concat(new_train_dfs, ignore_index=True)
    train_new = pd.concat([all_new_train, train_old], ignore_index=True)
    train_new = train_new.sort_values("listing_date").reset_index(drop=True)
    # Remove duplicates by company name
    train_new = train_new.drop_duplicates(subset=["company_name"], keep="first")

    # Combine test: old (2023-2025) + new (more 2025 + 2026)
    all_new_test = pd.concat(new_test_dfs, ignore_index=True)
    test_new = pd.concat([test_old, all_new_test], ignore_index=True)
    test_new = test_new.sort_values("listing_date").reset_index(drop=True)
    # Remove duplicates by company name
    test_new = test_new.drop_duplicates(subset=["company_name"], keep="first")

    print(f"\nNew train: {len(train_new)} rows, years: {sorted(train_new['year'].unique())}")
    print(f"New test:  {len(test_new)} rows, years: {sorted(test_new['year'].unique())}")

    # Premium/discount stats
    train_prem = (train_new["listing_gain_pct"] > 0).mean() * 100
    test_prem = (test_new["listing_gain_pct"] > 0).mean() * 100
    print(f"\nTrain premium %: {train_prem:.1f}%")
    print(f"Test premium %:  {test_prem:.1f}%")

    print("\nTrain per year:")
    print(train_new["year"].value_counts().sort_index())
    print("\nTest per year:")
    print(test_new["year"].value_counts().sort_index())

    # Save
    train_new.to_csv("alpha_eval_tasks/tasks/ipo-listing-prediction/environment/data/train.csv", index=False)
    test_new.to_csv("alpha_eval_tasks/tasks/ipo-listing-prediction/tests/data/test.csv", index=False)
    print("\nSaved expanded datasets!")


if __name__ == "__main__":
    main()
