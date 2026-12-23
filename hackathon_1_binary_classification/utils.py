"""Helper functions for orders_classification.ipynb."""

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import scorecardpy as sc
import seaborn as sns


def group_rare_categories(df, column, categories, other_label="Others"):
    """Return a copy of `column` where the listed `categories` are replaced by `other_label`."""
    return np.where(df[column].isin(categories), other_label, df[column])


def missing_values_summary(dfs, only_missing=True, sort_by=None, verbose=True):
    """Missing values per column, as a count and as % of the total observations.

    Works for any DataFrames (no column names are hardcoded), so it can be used in any project.

    dfs          : dict {name: DataFrame}, e.g. {'train': train, 'test': test}.
                   A single dataset is fine too: {'data': df}. Columns can differ between the DataFrames
                   (e.g. the target is only in train): they show <NA> where a column does not exist.
    only_missing : keep only the columns with at least one missing value in some DataFrame.
    sort_by      : column of the result to sort by (descending). Default: '% missing' of the first DataFrame.
    verbose      : print a title and the number of observations of each DataFrame.

    Returns a DataFrame with the columns Missing_<name> and Missing_<name>_% for every name in `dfs`.
    """
    parts = {}
    for name, df in dfs.items():
        parts[f"Missing_{name}"] = df.isnull().sum()
        parts[f"Missing_{name}_%"] = (df.isnull().mean() * 100).round(2)

    summary = pd.DataFrame(parts)
    summary.index.name = "Column"

    if only_missing:
        count_cols = [f"Missing_{name}" for name in dfs]
        summary = summary[(summary[count_cols].fillna(0) > 0).any(axis=1)]

    if sort_by is None:
        sort_by = f"Missing_{next(iter(dfs))}_%"
    summary = summary.sort_values(sort_by, ascending=False)

    # counts as integers (a column that is not in a DataFrame stays <NA>)
    for name in dfs:
        summary[f"Missing_{name}"] = summary[f"Missing_{name}"].astype("Int64")

    if verbose:
        print("MISSING VALUES per column (count and % of total observations)")
        print("Total observations: " + " | ".join(f"{name} = {len(df):,}" for name, df in dfs.items()))

    return summary


def get_rare_categories(train_col, other_col=None, min_count=1000):
    """Categories to group as 'Others': fewer than `min_count` rows in `train_col`,
    plus any category that only appears in `other_col` (e.g. the test set)."""
    counts = train_col.value_counts()
    frequent = set(counts[counts >= min_count].index)
    values = set(train_col.dropna().unique())
    if other_col is not None:
        values |= set(other_col.dropna().unique())
    return sorted(values - frequent)


def plot_target_rate(df, column, target="label", figsize=(10, 6)):
    """Bar plot of the average `target` for each category of `column`."""
    average_target = df.groupby(column)[target].mean()

    plt.figure(figsize=figsize)
    average_target.plot(kind="bar", color="skyblue")
    plt.xlabel("Categories")
    plt.ylabel("Average Target Variable")
    plt.title("Average Target Variable for Each Category")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_target_rate_and_counts(df, column, target="label", figsize=(10, 7), sort_by_rate=True, show_values=None):
    """Per category of `column`: number of rows (bars, left axis) and average `target` (dots, right axis).
    Bars are coloured by the average target (blue = low, red = high); the dashed line is the overall average.
    sort_by_rate: order the categories by average target (highest first).
    show_values: write counts and percentages on the plot; default None = only when there are 8 categories or less."""
    stats = df.groupby(column, observed=True)[target].agg(["mean", "size"])
    if sort_by_rate:
        stats = stats.sort_values("mean", ascending=False)
    overall = df[target].mean()
    x = np.arange(len(stats))
    many = len(stats) > 4
    if show_values is None:
        show_values = len(stats) <= 8
    if len(stats) > 8:
        figsize = (max(figsize[0], 0.4 * len(stats) + 4), figsize[1] + 1)

    # bar colour = risk of the category: blue (low rate) -> red (high rate), relative to the highest rate
    cmap = LinearSegmentedColormap.from_list("blue_red", ["#5BBCC0", "#EE7A72"])
    top = max(stats["mean"].max(), 1e-9)
    colors = [cmap(m / top) for m in stats["mean"]]

    fig, ax1 = plt.subplots(figsize=figsize)
    ax1.bar(x, stats["size"], color=colors, edgecolor="white", linewidth=1.5, width=0.65, zorder=2)
    ax1.set_ylabel("Number of rows", color="#555555", fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(stats.index.astype(str), rotation=45 if many else 0, ha="right" if many else "center")
    ax1.set_xlabel(column, fontsize=14)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax1.grid(axis="y", color="#e6e6e6", zorder=0)
    for xi, n in zip(x if show_values else [], stats["size"]):
        ax1.text(xi, n, f"{n:,}", ha="center", va="bottom", fontsize=12, color="#555555")

    ax2 = ax1.twinx()
    ax2.axhline(overall, color="#333333", linestyle="--", linewidth=1, alpha=0.7, zorder=1)
    ax2.plot(x, stats["mean"], "o", color="#2b3a55", markersize=11 if show_values else 7, markeredgecolor="white",
             markeredgewidth=2 if show_values else 1, zorder=4)
    for xi, m in zip(x if show_values else [], stats["mean"]):
        ax2.annotate(f"{m:.1%}", (xi, m), textcoords="offset points", xytext=(0, 14), ha="center",
                     fontsize=13, fontweight="bold", color="#2b3a55",
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2b3a55", lw=1), zorder=5)
    ax2.set_ylim(0, max(stats["mean"].max(), overall) * 1.25)
    ax2.set_ylabel(f"Average {target} (dots)", color="#2b3a55", fontsize=14)
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax2.grid(False)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.tick_params(length=0, labelsize=13)
    ax1.spines["left"].set_color("#cccccc"); ax1.spines["bottom"].set_color("#cccccc")
    ax2.spines["right"].set_color("#cccccc"); ax2.spines["left"].set_visible(False)

    fig.suptitle(f"{column}", fontsize=18, fontweight="bold", y=0.99)
    ax1.set_title(f"bars = number of rows (blue = low {target} rate, red = high)  |  dots = average {target}  |  dashed = overall {overall:.1%}",
                  fontsize=12, color="#555555")
    plt.tight_layout()
    plt.show()


def plot_lower_triangle_corr(df, figsize=(12, 8), method="pearson", title=None):
    """Heatmap of the lower triangle of the correlation matrix of `df` (method: pearson, spearman or kendall).
    Returns the lower-triangle matrix."""
    cor_mat = df.corr(method=method)
    upper_triangle_mask = np.triu(np.ones(cor_mat.shape)).astype(bool)
    cor_mat_lower = cor_mat.mask(upper_triangle_mask)

    plt.figure(figsize=figsize)
    sns.heatmap(cor_mat_lower, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, linewidths=0.5,
                annot_kws={"size": 11}, cbar_kws={"label": f"{method} correlation"})
    plt.title(title or f"{method.capitalize()} correlation", fontsize=15)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()
    return cor_mat_lower


def high_corr_pairs(corr, threshold=0.5):
    """Pairs of variables with |correlation| >= `threshold`, from a correlation matrix, strongest first."""
    lower = corr.where(np.tril(np.ones(corr.shape), k=-1).astype(bool))
    pairs = lower.stack().rename("corr").reset_index()
    pairs.columns = ["variable_1", "variable_2", "corr"]
    pairs = pairs[pairs["corr"].abs() >= threshold]
    return pairs.reindex(pairs["corr"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def woe_transform(df, columns, target="label"):
    """Replace each variable in `columns` by the WOE (weight of evidence) of its bin, with scorecardpy.

    Numeric and categorical variables both become numbers on the same scale (missing values get their own bin),
    so they can be compared with each other, for example in a correlation matrix. `df[target]` must be 0/1.
    Returns a DataFrame with the same column names as `columns`.
    """
    bins = sc.woebin(df[list(columns) + [target]], y=target, no_cores=1, print_info=False)
    woe = sc.woebin_ply(df[list(columns)], bins, no_cores=1, print_info=False)
    woe = woe.rename(columns=lambda c: c.removesuffix("_woe"))
    return woe[list(columns)]   # same order as `columns`


def get_unique_values(s):
    values_list = s.replace(' ', '').split(';')
    
    values_list = [i for i in values_list if i in ['E', 'S', 'N']]
    
    unique_values = set(values_list)
    unique_values_str = ', '.join(unique_values)
    
    if unique_values_str == '':
        return 'unknown'
    else:
        return unique_values_str

def make_confmat_pretty(confmat):
    # Plot the confusion matrix
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.matshow(confmat, cmap=plt.cm.Blues, alpha=0.4)
    for i in range(confmat.shape[0]):
        for j in range(confmat.shape[1]):
            ax.text(x=j, y=i,
                    s=confmat[i, j],
                    va='center', ha='center')
    plt.xlabel('predicted label')
    plt.ylabel('true label')
    plt.title('Confusion Matrix')
    plt.show()
    
#Function to separate categorical and numerical features to insert in pipeline
def separate_cat_num_feat(df, columns_drop=None):
    if columns_drop:
        features = df.drop(columns=columns_drop).columns.tolist()
    else:
        features = df.columns.tolist()
    
    categorical_features = [i for i in features if df[i].dtype == 'object' or df[i].dtype == 'bool']
    numerical_features = [i for i in features if df[i].dtype == 'int64' or df[i].dtype == 'float']
    
    if len(features) != len(categorical_features) + len(numerical_features):
        print('Warning, there are missing categories in the separation procedure')
        print('Features length: {}, categorical_features length: {}, numerical_features length: {}'.format(len(features),
                                                                                                           len(categorical_features),
                                                                                                           len(numerical_features)))
        print(df.dtypes)
    return categorical_features, numerical_features

def calc_amount_metrics(df, y_pred):
    df['prediction'] = y_pred
    
    fpa = df[(df['label'] == 0) & (df['prediction'] == 1)]['amount_usd'].sum()
    tpa = df[(df['label'] == 1) & (df['prediction'] == 1)]['amount_usd'].sum()
    
    fp = df[(df['label'] == 0) & (df['prediction'] == 1)].shape[0]
    tn = df[(df['label'] == 0) & (df['prediction'] == 0)].shape[0]

    fpa = df[(df['label'] == 0) & (df['prediction'] == 1)]['amount_usd'].sum()
    tna = df[(df['label'] == 0) & (df['prediction'] == 0)]['amount_usd'].sum()
    
    tpa = tpa/(tpa+fpa)
    fpr = fp/(fp+tn)
    fpa = fpa/(fpa+tna)
    
    return round(tpa*100, 2), round(fpr*100, 2), round(fpa*100, 2)


def iv_verdict(iv):
    """Plain-words reading of an Information Value."""
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv <= 0.5:
        return "strong"
    return "suspiciously strong (check for leakage)"


def woe_bins_and_iv(df, column, target="label", plot=True):
    """WOE binning of ONE variable with scorecardpy, for any binary target.

    Prints the Information Value (IV) of `column` with a verdict, plots the bins (share of orders and
    bad rate per bin) and returns the table of bins: count, bad rate, WOE and IV of each bin.
    Missing values get their own bin. `df[target]` must be 0/1.
    """
    bins = sc.woebin(df[[column, target]], y=target, no_cores=1, print_info=False)
    table = bins[column]

    # categorical bins that group several categories have very long names ("ES%,%GB%,%DE..."):
    # call the bins bin_1 ... bin_n in the plot and show which categories are in each bin in a table
    grouped = table["bin"].str.contains("%,%").any()
    if grouped:
        table = table.assign(bin_name=[f"bin_{i + 1}" for i in range(len(table))])
        table["bin"] = table["bin"].str.replace("%,%", ", ", regex=False)

    iv = table["total_iv"].iloc[0]
    print(f"IV of {column}: {iv:.3f} -> {iv_verdict(iv)}")

    if plot:
        figs = sc.woebin_plot(bins)
        for fig in figs.values():
            # 25% bigger figure, and 15% empty space above the highest bar/dot (so labels do not touch the border)
            fig.set_size_inches(*(fig.get_size_inches() * 1.25))
            for ax in fig.axes:
                ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
            # bad-rate labels (blue text on the second axis): put them next to the dot on a white box,
            # on the side where the line does not go, so line and values do not cross
            for ax in fig.axes:
                # bar labels ("53.4%, 101585"): bigger font and a gap between the label and the bar
                for t in [t for t in ax.texts if t.get_text().endswith("%") is False and "%," in t.get_text()]:
                    x, y = t.get_position()
                    txt = t.get_text()
                    t.remove()
                    ax.annotate(txt, (x, y), textcoords="offset points", xytext=(0, 7), ha="center", va="bottom",
                                fontsize=12, zorder=9)
                labels_ = [t for t in ax.texts if t.get_text().endswith("%") and "," not in t.get_text()]
                for i, t in enumerate(labels_):
                    x, y = t.get_position()
                    txt, color = t.get_text(), t.get_color()
                    t.remove()
                    side = -1 if (i == 0 and len(labels_) > 1) else 1   # first dot: label on its left, others: right
                    dy = -12 if 0 < i < len(labels_) - 1 else 0         # middle dots: below, away from the bar text
                    ax.annotate(txt, (x, y), textcoords="offset points", xytext=(side * 9, dy), color=color,
                                ha="right" if side < 0 else "left", va="center", fontsize=12, zorder=10,
                                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
            # move the good/bad legend out of the chart (below the x axis), so it never hides the bars
            for ax in fig.axes:
                ax.tick_params(axis="both", labelsize=12)
                ax.xaxis.label.set_size(13)
                ax.yaxis.label.set_size(13)
                for loc in ("left", "center", "right"):
                    if ax.get_title(loc=loc):
                        ax.set_title(ax.get_title(loc=loc), loc=loc, fontsize=15)
                legend = ax.get_legend()
                if legend is not None:
                    handles = legend.legend_handles
                    labels = [t.get_text() for t in legend.get_texts()]
                    legend.remove()
                    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=13)
            if grouped:
                for ax in fig.axes:
                    if ax.get_xticks().size == len(table):
                        ax.set_xticklabels(table["bin_name"])
        plt.show()
        if grouped:
            from IPython.display import display
            with pd.option_context("display.max_colwidth", None):
                display(table[["bin_name", "bin"]].rename(columns={"bin": "categories in the bin"}).set_index("bin_name"))

    columns = ["bin", "count", "count_distr", "good", "bad", "badprob", "woe", "bin_iv"]
    if grouped:
        columns = ["bin_name"] + columns
    return table[columns].reset_index(drop=True)


def evaluate_ranking(y_true, proba, top_shares=(0.05, 0.10, 0.20)):
    """Threshold-free quality of a model's fraud probabilities, for any binary target.

    - AUC: chance that a random fraud order gets a higher probability than a random good one.
    - KS: largest gap between the share of fraud and the share of good orders caught, sorted by probability.
    - PR-AUC (average precision): like AUC but focused on the rare class, so it is harsher on imbalanced data.
    - recall@top x%: share of ALL fraud found when we flag only the x% orders with the highest probability.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    fpr_, tpr_, _ = roc_curve(y_true, proba)
    result = {
        "AUC": roc_auc_score(y_true, proba),
        "KS": (tpr_ - fpr_).max(),
        "PR-AUC": average_precision_score(y_true, proba),
    }
    order = np.argsort(-proba)
    for share in top_shares:
        n_top = int(round(share * len(y_true)))
        result[f"recall@top {share:.0%}"] = y_true[order[:n_top]].sum() / y_true.sum()
    return result


def aggregate_importance(feature_names, values, variables):
    """Sum the importance of the one-hot columns of each original variable (e.g. payment_method_grouped_Others
    + payment_method_grouped_Unknown + ... -> payment_method_grouped). Returns a Series, sorted, summing to 1."""
    importance = pd.Series(np.abs(np.asarray(values, dtype=float)), index=feature_names)
    totals = {}
    for name, value in importance.items():
        clean = name.split("__", 1)[-1].replace("missingindicator_", "", 1)
        # the longest variable name that the column starts with (so that "bin_type" is not mixed with "bin_type_grouped")
        owner = max((v for v in variables if clean.startswith(v)), key=len, default=clean)
        totals[owner] = totals.get(owner, 0.0) + value
    return (pd.Series(totals) / sum(totals.values())).sort_values(ascending=False)


class FrequencyEncoder:
    """Custom scikit-learn transformer (frequency encoding) for ONE column.

    fit: remembers how many times each value appears in the training data.
    transform: replaces each value by that count (0 for a value never seen in training).
    fit_transform (used on the training data): the order itself is not counted, so the training rows see the same kind of
    number as new rows (how many OTHER training orders have this value). Works inside a Pipeline / ColumnTransformer and in
    cross-validation, where it is learned again on each training fold (no leakage).
    """

    def __init__(self, name="value_seen_before"):
        self.name = name

    def get_params(self, deep=True):
        return {"name": self.name}

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y=None):
        values = pd.Series(np.asarray(X).ravel())
        self.counts_ = values.value_counts()
        return self

    def transform(self, X):
        values = pd.Series(np.asarray(X).ravel())
        return values.map(self.counts_).fillna(0).to_numpy(dtype=float).reshape(-1, 1)

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X) - 1

    def get_feature_names_out(self, input_features=None):
        return np.array([self.name])



# ---------------------------------------------------------------------------------------------------------------
# Features from the order date and from the history of the orders (section 11 of the notebook)
# ---------------------------------------------------------------------------------------------------------------
def cyclical_time_features(order_date):
    """Hour of the day and day of the week as sin/cos pairs, so that 23:00 is close to 00:00 and Sunday is close to Monday."""
    order_date = pd.to_datetime(order_date)
    out = pd.DataFrame(index=order_date.index)
    out["hour_sin"] = np.sin(2 * np.pi * order_date.dt.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * order_date.dt.hour / 24)
    out["weekday_sin"] = np.sin(2 * np.pi * order_date.dt.weekday / 7)
    out["weekday_cos"] = np.cos(2 * np.pi * order_date.dt.weekday / 7)
    out["is_weekend"] = (order_date.dt.weekday >= 5).astype(int)
    return out


def _past_counts(order_date, key, windows):
    """For each row: number of EARLIER rows with the same key in the last `windows`, and hours since the previous row with the same key."""
    frame = pd.DataFrame({"order_date": order_date.to_numpy(), "key": key.to_numpy(), "one": 1.0, "row": np.arange(len(order_date))})
    frame = frame.sort_values(["key", "order_date"], kind="stable")
    out = pd.DataFrame(index=np.arange(len(order_date)))
    for window in windows:
        counts = frame.set_index("order_date").groupby("key")["one"].rolling(window, closed="left").count()   # closed='left': the order itself is not counted
        out[f"same_{window.lower()}"] = pd.Series(counts.to_numpy(), index=frame["row"].to_numpy()).fillna(0)   # no earlier order = 0
    previous = frame.groupby("key")["order_date"].shift(1)
    out["hours_since_previous"] = pd.Series(((frame["order_date"] - previous).dt.total_seconds() / 3600).to_numpy(), index=frame["row"].to_numpy())
    return out


def order_history_features(df, windows=("1D", "7D", "30D")):
    """Rolling features that only look at EARLIER orders (never at the label, never at the future).

    - amount_*: how many earlier orders had the same exact amount in the last 1/7/30 days, and the hours since the last one.
    - card_*: the same for orders with the same card details (brand, type, expiry, billing country, AVS code). The data has no
      customer id, so the card details are the closest thing to "the same customer". Orders without card details get NaN.
    - amount_vs_email_avg: the amount divided by the average amount that this email spent in the last 180 days.
    Works on any mix of orders (train + test together), the rows can be in any order. Returns a DataFrame with the same index.
    """
    df = df.reset_index(drop=False) if df.index.has_duplicates else df.copy()
    out = pd.DataFrame(index=df.index)
    amount = _past_counts(df["order_date"], df["amount_usd"].astype(str), windows)
    card_cols = ["bin_brand", "bin_type", "card_expiration_date", "billing_address_country_code", "avs_code"]
    card_key = df[card_cols].astype(str).agg("|".join, axis=1)
    has_card = df["card_expiration_date"].notna().to_numpy()
    card = _past_counts(df["order_date"], card_key, windows)
    for name, table, valid in [("amount", amount, np.ones(len(df), dtype=bool)), ("card", card, has_card)]:
        for column in table.columns:
            out[f"{name}_{column}"] = table[column].where(valid).to_numpy()
    out["amount_vs_email_avg"] = (df["amount_usd"] / df["email_amount_spent_avg_180d"]).to_numpy()
    return out


# ---------------------------------------------------------------------------------------------------------------
# Risk deciles and calibration (section 12 of the notebook)
# ---------------------------------------------------------------------------------------------------------------
def decile_table(y_true, proba, n_groups=10):
    """Sort the orders from the highest to the lowest probability, cut them in `n_groups` equal groups and describe each group."""
    frame = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)}).sort_values("p", ascending=False).reset_index(drop=True)
    frame["group"] = np.minimum(frame.index * n_groups // len(frame), n_groups - 1) + 1       # 1 = riskiest group
    table = frame.groupby("group").agg(orders=("y", "size"), frauds=("y", "sum"), fraud_rate=("y", "mean"), mean_predicted=("p", "mean"))
    table["lift"] = table["fraud_rate"] / frame["y"].mean()
    table["share_of_all_frauds"] = table["frauds"] / frame["y"].sum()
    table["cumulative_share_of_frauds"] = table["share_of_all_frauds"].cumsum()
    return table
