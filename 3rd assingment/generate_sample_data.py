"""
generate_sample_data.py
-----------------------
Generates a realistic but intentionally dirty dataset for demonstrating
the Data Cleaning & Reporting Automation pipeline.

Intentional problems introduced:
  - Missing values across multiple columns
  - Duplicate rows
  - Outlier values (extreme salaries, negative ages)
  - Inconsistent string casing (SALES, sales, Sales)
  - Extra whitespace in strings
  - Mixed date formats
  - Inconsistent boolean representations
"""

import os
import random
import numpy as np
import pandas as pd

random.seed(42)
np.random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────
N = 300  # base records

DEPARTMENTS   = ["Sales", "SALES", "sales", "Engineering", "ENGINEERING",
                 "HR", "hr", "Finance", "FINANCE", "Marketing"]
REGIONS       = ["North", "NORTH", "South", "south", "East", "West", "WEST"]
BOOL_VARIANTS = [True, False, "yes", "no", "1", "0", "TRUE", "FALSE"]

DATE_FORMATS   = [
    "%Y-%m-%d", "%d/%m/%Y", "%m-%d-%Y", "%d-%b-%Y", "%Y/%m/%d"
]


def random_date(start_year=2015, end_year=2024):
    y  = random.randint(start_year, end_year)
    m  = random.randint(1, 12)
    d  = random.randint(1, 28)
    dt = pd.Timestamp(year=y, month=m, day=d)
    fmt = random.choice(DATE_FORMATS)
    return dt.strftime(fmt)


def random_email(name: str) -> str:
    domains = ["gmail.com", "yahoo.com", "outlook.com", "company.org"]
    clean   = name.lower().replace(" ", ".")
    return f"{clean}@{random.choice(domains)}"


def random_phone() -> str:
    formats = [
        f"+1-{random.randint(200,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}",
        f"({random.randint(200,999)}) {random.randint(100,999)}-{random.randint(1000,9999)}",
        f"{random.randint(2000000000, 9999999999)}",
    ]
    return random.choice(formats)


# ── Build base data ──────────────────────────────────────────────────────────
first_names = ["Alice", "Bob", "Carol", "David", "Eve", "Frank", "Grace",
               "Hank", "Ivy", "Jack", "Karen", "Leo", "Mia", "Noah", "Olivia",
               "Paul", "Quinn", "Rachel", "Sam", "Tina"]
last_names  = ["Smith", "Johnson", "Williams", "Jones", "Brown", "Davis",
               "Miller", "Wilson", "Moore", "Taylor", "Anderson", "Thomas",
               "Jackson", "White", "Harris", "Martin", "Garcia", "Martinez"]

names      = [f"{random.choice(first_names)} {random.choice(last_names)}" for _ in range(N)]
ages       = np.random.randint(22, 62, N).astype(float)
salaries   = np.random.normal(65_000, 18_000, N).round(2)
sales      = np.random.exponential(50_000, N).round(2)
ratings    = np.round(np.random.uniform(1.0, 5.0, N), 1)
discounts  = np.round(np.random.uniform(0, 0.35, N), 3)
departments= [random.choice(DEPARTMENTS) for _ in range(N)]
regions    = [random.choice(REGIONS) for _ in range(N)]
join_dates = [random_date() for _ in range(N)]
emails     = [random_email(n) for n in names]
phones     = [random_phone() for _ in range(N)]
is_active  = [random.choice(BOOL_VARIANTS) for _ in range(N)]

df = pd.DataFrame({
    "Name":       names,
    "Age":        ages,
    "Department": departments,
    "Region":     regions,
    "Salary":     salaries,
    "Sales":      sales,
    "Rating":     ratings,
    "Discount":   discounts,
    "JoinDate":   join_dates,
    "Email":      emails,
    "Phone":      phones,
    "IsActive":   is_active,
})

# ── Introduce whitespace noise ───────────────────────────────────────────────
noise_idx = random.sample(range(N), 30)
for i in noise_idx:
    df.at[i, "Name"]       = "  " + df.at[i, "Name"] + "  "
    df.at[i, "Department"] = df.at[i, "Department"].upper() + "  "

# ── Introduce missing values ─────────────────────────────────────────────────
for col, pct in [("Age", 0.08), ("Salary", 0.07), ("Email", 0.05),
                 ("Phone", 0.06), ("Rating", 0.09), ("JoinDate", 0.04),
                 ("Department", 0.03), ("Region", 0.04), ("Discount", 0.05),
                 ("IsActive", 0.04)]:
    miss_idx = random.sample(range(N), int(N * pct))
    df.loc[miss_idx, col] = np.nan

# ── Introduce outliers ───────────────────────────────────────────────────────
outlier_idx = random.sample(range(N), 10)
for i in outlier_idx[:5]:
    df.at[i, "Salary"] = random.choice([500_000, 750_000, -5_000])
for i in outlier_idx[5:]:
    df.at[i, "Age"]    = random.choice([-5, 120, 999])
    df.at[i, "Sales"]  = random.choice([2_000_000, -10_000])

# ── Introduce duplicates ─────────────────────────────────────────────────────
dup_rows = df.sample(20, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

# ── Save ─────────────────────────────────────────────────────────────────────
os.makedirs("data/raw", exist_ok=True)
output_path = os.path.join("data", "raw", "employees_raw.csv")
df.to_csv(output_path, index=False)

print(f"[OK] Sample dirty dataset saved  ->  {output_path}")
print(f"   Rows: {len(df)}  |  Columns: {len(df.columns)}")
print(f"   Missing cells: {df.isna().sum().sum()}")
print(f"   Duplicate rows introduced: 20")
print(f"   Outlier rows introduced: 10")
