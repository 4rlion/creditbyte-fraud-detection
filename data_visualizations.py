from imports import *

def plot_resampling_counts(
    methods: Dict[str, Tuple[np.ndarray, np.ndarray]]
) -> None:
    """
    Plot class distribution counts across different resampling methods.
    Created with artificial intelligence.

    Parameters
    ----------
    methods : dict
        A dictionary mapping resampling method names to tuples (X_res, y_res).
        - X_res : array-like, resampled feature set.
        - y_res : array-like, resampled labels.

    Returns
    -------
    None
        Displays a bar plot comparing fraud vs non-fraud counts
        for each method.
    """
    counts = []
    for method, (X_res, y_res) in methods.items():
        value_counts = pd.Series(y_res).value_counts()
        for cls, cnt in value_counts.items():
            counts.append({"Method": method, "Class": cls, "Count": cnt})

    df_counts = pd.DataFrame(counts)

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=df_counts,
        x="Method",
        y="Count",
        hue="Class",
        palette="mako",
    )
    plt.title("Fraud vs Non-Fraud Counts Across Resampling Methods")
    plt.xticks(rotation=30)

    for p in ax.patches:
        height = int(p.get_height())
        ax.annotate(
            f"{height}",
            (p.get_x() + p.get_width() / 2.0, height),
            ha="center",
            va="bottom",
            fontsize=9,
            color="black",
            xytext=(0, 3),
            textcoords="offset points",
        )

    plt.show()


def evaluate_models(
    Classifiers: Dict[str, object],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    amounts: object,
) -> pd.DataFrame:
    """
    Evaluate multiple classifiers on validation data and compute
    model + business metrics. Created with artificial intelligence.

    Parameters
    ----------
    Classifiers : dict
        A dictionary mapping classifier names to trained model objects.
    X_val : pandas.DataFrame
        Validation feature set containing 'Amount_orig'.
    y_val : pandas.Series or array-like
        True labels for the validation set.
    amounts : unused
        Placeholder for transaction amount scaling (not directly used).

    Returns
    -------
    results : pandas.DataFrame
        Evaluation metrics including:
        - Resampling Technique
        - Recall (class=1)
        - Macro Recall
        - Precision (class=1)
        - Net Savings
        - Max FP Cost
    """
    results = pd.DataFrame(
        columns=[
            "Resampling Technique",
            "Recall (class=1)",
            "Macro Recall",
            "Precision (class=1)",
            "Net Savings",
            "Max FP Cost",
        ]
    )

    for classifier in Classifiers:
        model = Classifiers[classifier]
        y_pred = model.predict(X_val)

        recall_1 = recall_score(y_val, y_pred, pos_label=1)
        macro_recall = recall_score(y_val, y_pred, average="macro")
        precision_1 = precision_score(y_val, y_pred, pos_label=1)

        val_with_amounts = X_val.copy()
        val_with_amounts["actual"] = y_val
        val_with_amounts["predicted"] = y_pred

        cost_savings = val_with_amounts.loc[
            (val_with_amounts["predicted"] == 1)
            & (val_with_amounts["actual"] == 1),
            "Amount_orig",
        ].sum()

        fraud_cost = val_with_amounts.loc[
            (val_with_amounts["predicted"] == 0)
            & (val_with_amounts["actual"] == 1),
            "Amount_orig",
        ].sum()

        net_savings = cost_savings - fraud_cost
        fp_count = (
            (val_with_amounts["predicted"] == 1)
            & (val_with_amounts["actual"] == 0)
        ).sum()
        max_fp_cost = net_savings / fp_count if fp_count > 0 else float("nan")

        results.loc[classifier] = [
            classifier,
            f"{recall_1 * 100:.2f}%",
            f"{macro_recall * 100:.2f}%",
            f"{precision_1 * 100:.2f}%",
            net_savings,
            max_fp_cost,
        ]
    return results


def plot_creditbyte_metrics(model_performances: pd.DataFrame) -> None:
    """
    Plot recall and precision metrics for models across resampling techniques.
    Created with artificial intelligence.

    Parameters
    ----------
    model_performances : pandas.DataFrame
        Output from evaluate_models(), must contain columns:
        - 'Resampling Technique'
        - 'Recall (class=1)'
        - 'Precision (class=1)'

    Returns
    -------
    None
        Displays grouped bar plots for detection rate (recall) and precision.
    """
    variables = ["Recall (class=1)", "Precision (class=1)"]

    bar_data = model_performances.melt(
        id_vars=["Resampling Technique"],
        value_vars=variables,
        var_name="Metric",
        value_name="Score",
    )

    bar_data["Score"] = bar_data["Score"].str.replace("%", "").astype(float)
    bar_data["Metric"] = bar_data["Metric"].replace(
        {"Recall (class=1)": "Recall", "Precision (class=1)": "Precision"}
    )

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=bar_data,
        x="Metric",
        y="Score",
        hue="Resampling Technique",
        palette="mako",
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            fontsize=10,
            color="white",
            label_type="edge",
            padding=-15,
        )

    plt.title("Key Performance Metrics by Resampling Technique")
    plt.ylabel("Score (%)")
    plt.xlabel("Metric")
    plt.legend(title="Technique")
    plt.show()


def plot_business_metrics(
    model_performances: pd.DataFrame,
    n_transactions: int,
) -> None:
    """
    Plot business impact metrics (Net Savings & Max FP Cost)
    normalized to 10k transactions. Created with artificial
    intelligence.

    Parameters
    ----------
    model_performances : pandas.DataFrame
        Output from evaluate_models(), must contain
        'Net Savings' and 'Max FP Cost'.
    n_transactions : int
        Number of transactions in the validation set
        (used for scaling).

    Returns
    -------
    None
        Displays grouped bar plots of Net Savings and Max FP
        Cost per 10k transactions.
    """
    df = model_performances.copy()
    df["Net Savings"] = df["Net Savings"] / n_transactions * 10_000
    df["Max FP Cost"] = df["Max FP Cost"] / n_transactions * 10_000

    bar_data = df.melt(
        id_vars=["Resampling Technique"],
        value_vars=["Net Savings", "Max FP Cost"],
        var_name="Metric",
        value_name="Value",
    )

    bar_data["Metric"] = bar_data["Metric"].replace(
        {
            "Net Savings": "Net Savings ($ per 10k Txns)",
            "Max FP Cost": "Max FP Cost ($ per 10k Txns)",
        }
    )

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=bar_data,
        x="Metric",
        y="Value",
        hue="Resampling Technique",
        palette="mako",
    )

    for container in ax.containers:
        ax.bar_label(
            container,
            labels=[f"${v.get_height():,.0f}" for v in container],
            fontsize=10,
            color="white",
            label_type="edge",
            padding=-15,
        )

    plt.title("Business Impact Metrics by Resampling Technique")
    plt.ylabel("Amount ($ per 10k Txns)")
    plt.xlabel("Metric")
    plt.legend(title="Technique")
    plt.show()

