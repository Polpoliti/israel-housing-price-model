"""Generate notebooks/01_eda.ipynb (run with `make eda`, which also executes it).

The notebook is for exploration and presentation only; all logic it uses
lives in ``src/housing_price``.
"""

import nbformat as nbf

cells = [
    nbf.v4.new_markdown_cell(
        "# Exploratory data analysis\n\n"
        "Clean deals from `make data`: whole-apartment sales in 10 cities since 2019."
    ),
    nbf.v4.new_code_cell(
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "from housing_price.config import settings\n\n"
        "df = pd.read_parquet(settings.processed_dir / 'deals.parquet')\n"
        "print(f'{len(df):,} deals, {df.deal_date.min().date()} to {df.deal_date.max().date()}')\n"
        "df.head()"
    ),
    nbf.v4.new_markdown_cell("## Deals and median price per m² by city"),
    nbf.v4.new_code_cell(
        "(df.groupby('city')\n"
        "   .agg(deals=('price', 'size'), median_price=('price', 'median'),\n"
        "        median_ppsqm=('price_per_sqm', 'median'), median_area=('area_sqm', 'median'))\n"
        "   .sort_values('median_ppsqm', ascending=False).round(0))"
    ),
    nbf.v4.new_markdown_cell(
        "## Market trend\n\nMedian price per m² per quarter. The trend is why a random "
        "train/test split would be misleading: the test period sits at a different price level."
    ),
    nbf.v4.new_code_cell(
        "q = (df.assign(q=df.deal_date.dt.to_period('Q').dt.to_timestamp())\n"
        "       .groupby(['q', 'city'])['price_per_sqm'].median().unstack())\n"
        "ax = q.plot(figsize=(10, 5), lw=1.5)\n"
        "ax.set(ylabel='Median NIS per m²', xlabel='')\n"
        "ax.legend(ncol=2, fontsize=8)\n"
        "plt.show()"
    ),
    nbf.v4.new_markdown_cell("## Price distribution (log scale)"),
    nbf.v4.new_code_cell(
        "fig, ax = plt.subplots(figsize=(8, 4))\n"
        "ax.hist(np.log10(df.price), bins=80, color='#3b6ea8')\n"
        "ax.set(xlabel='log10(price NIS)', ylabel='deals')\n"
        "plt.show()\n"
        "df.price.describe(percentiles=[.01, .1, .5, .9, .99]).round(0)"
    ),
    nbf.v4.new_markdown_cell(
        "## How much does location inside a city matter?\n\n"
        "Spread of median price per m² between gushim (blocks with 20+ deals). "
        "A wide spread inside a city is why the gush feature matters."
    ),
    nbf.v4.new_code_cell(
        "g = df.groupby(['city', 'gush']).filter(lambda x: len(x) >= 20)\n"
        "gush_med = g.groupby(['city', 'gush'])['price_per_sqm'].median()\n"
        "cols = ['count', 'min', '25%', '50%', '75%', 'max']\n"
        "spread = gush_med.groupby('city').describe()[cols]\n"
        "spread.assign(max_over_min=spread['max'] / spread['min']).round(1)"
    ),
    nbf.v4.new_markdown_cell("## Area, rooms and building age"),
    nbf.v4.new_code_cell(
        "fig, axes = plt.subplots(1, 3, figsize=(14, 4))\n"
        "df.area_sqm.plot.hist(bins=60, ax=axes[0], title='Area (m²)')\n"
        "df.rooms.value_counts().sort_index().plot.bar(ax=axes[1], title='Rooms')\n"
        "(df.deal_date.dt.year - df.year_built).plot.hist(bins=60, ax=axes[2],"
        " title='Building age at sale')\n"
        "plt.tight_layout(); plt.show()\n"
        'print(f"year_built missing: {df.year_built.isna().mean():.1%}")'
    ),
    nbf.v4.new_markdown_cell(
        "## New vs. second-hand\n\nNew buildings (age 0-2) sell at a premium per m² "
        "in most cities, which the model can learn from `building_age`."
    ),
    nbf.v4.new_code_cell(
        "age = df.deal_date.dt.year - df.year_built\n"
        "df.assign(new=np.where(age <= 2, 'new (0-2y)', 'second-hand'))"
        ".groupby(['city', 'new'])['price_per_sqm'].median().unstack().round(0)"
    ),
]

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_eda.ipynb")
