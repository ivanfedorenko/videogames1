import marimo

__generated_with = "0.24.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>Load data and convert variables to proper types</b>
    """)
    return


@app.cell
def _():
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    df = pd.read_csv('Secrets_Quasi_2023.csv')
    return df, pd, sm, smf


@app.cell
def _(df):
    # Get a list of variables (columns)
    variables = df.columns.tolist()
    print(variables)
    #check the datatypes
    data_types = df.dtypes
    print(data_types)
    #CONVERT TO THE RELEVANT TYPE
    columns_to_convert = ['Facebook', 'Brand', 'Franchise', 'Sales', 'Reviews']
    df[columns_to_convert] = df[columns_to_convert].astype(int)
    df['Genre'] = df['Genre'].astype('category')
    df['Publisher'] = df['Publisher'].astype('category')
    return


@app.cell
def _(df):
    #checking for missing values (11 missing in Rating cant be used for instruments)
    df.info()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>Create Year and Season dummies then resave</b>
    """)
    return


@app.cell
def _(df, pd):
    # Step 1: Convert ReleaseDate to datetime
    df['ReleaseDate'] = pd.to_datetime(df['ReleaseDate'], format='%m/%d/%Y')
    df['Month'] = df['ReleaseDate'].dt.month
    df['Year'] = df['ReleaseDate'].dt.year
    df['Season'] = pd.cut(df['Month'], bins=[0, 3, 6, 9, 12], labels=['Winter', 'Spring', 'Summer', 'Fall'])
    # Define seasons
    season_dummies = pd.get_dummies(df['Season'], prefix='Season', drop_first=True).astype(int)
    df_1 = pd.concat([df, season_dummies], axis=1)
    df_1['Year_Dummy'] = (df_1['Year'] == 2018).astype(int)
    # Create dummies for the Year and Season columns
    # Step 4: Concatenate season dummies to the main dataframe
    # Drop the 'Month', 'Year' and 'Season' columns if they are no longer needed
    # Save the DataFrame as a .csv file
    #df.to_csv('Secrets_Quasi_2023v2.csv', index=False)
    df_1.drop(['Month', 'Season', 'Year'], axis=1, inplace=True)
    return (df_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <B>Table 2 Summary of dependent variables</b>
    """)
    return


@app.cell
def _(df_1):
    # Calculate summary statistics and round them to two decimal places for TABLE 1
    summary_stats = df_1[['Sales', 'Reviews', 'Rating', 'Price']].describe().round(2)
    # Print the summary statistics
    print('Table 2. Summary of dependent variables')
    print(summary_stats)
    return


@app.cell
def _(df_1, pd):
    #beta_counts = df['Beta'].value_counts().reset_index()
    #print(beta_counts)
    df_1['closed'] = df_1['Beta'].apply(lambda x: 1 if x == 1 else 0)
    #create binary variables for open and closed beta testing: Early Access = 2 counts as open
    df_1['open'] = df_1['Beta'].apply(lambda x: 1 if x in [2, 3] else 0)
    closed_counts = df_1['closed'].value_counts().reset_index()
    open_counts = df_1['open'].value_counts().reset_index()
    beta_table = pd.merge(closed_counts, open_counts, left_index=True, right_index=True, suffixes=('_Closed', '_Open'))
    # Print the summary table
    print('Table 3. Summary of Closed and Open beta testing')
    print(beta_table)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>Table 3 Beta Testing by Brand</b>
    """)
    return


@app.cell
def _(df_1, pd):
    # Tabulate 'Brand' and 'closed beta' with row and column totals
    brand_closed_tab = pd.crosstab(df_1['Brand'], df_1['closed'], margins=True, margins_name='Total')
    brand_open_tab = pd.crosstab(df_1['Brand'], df_1['open'], margins=True, margins_name='Total')
    genre_closed_tab = pd.crosstab(df_1['Genre'], df_1['closed'], margins=True, margins_name='Total')
    genre_open_tab = pd.crosstab(df_1['Genre'], df_1['open'], margins=True, margins_name='Total')
    brand_table = pd.merge(brand_closed_tab, brand_open_tab, left_index=True, right_index=True, suffixes=('_Closed', '_Open'))
    # Print the tabulations
    print('Table 4 Beta testing Startegy by Brand')
    print(brand_table)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>Log Transformation</b>
    """)
    return


@app.cell
def _(df_1):
    import numpy as np
    # Create the 'lgsales' variable by taking the log of 'Sales'
    df_1['lgsales'] = np.log(df_1['Sales'])
    # Create the 'lgwom' variable by taking the log of 'WOM'
    df_1['lgwom'] = np.log(df_1['Reviews'])
    return (np,)


@app.cell(hide_code=True)
def _():
    #print(df.columns)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>#Preliminary Analysis (OLS)</b>
    """)
    return


@app.cell
def _(df_1):
    # Create interaction terms
    df_1['Brand_closed'] = df_1['Brand'] * df_1['closed']
    df_1['Brand_open'] = df_1['Brand'] * df_1['open']
    return


@app.cell
def _():
    #check for the volume of games released by season
    #print(df[['Season_Fall', 'Season_Spring', 'Season_Summer']].sum())
    return


@app.cell
def _(df_1, pd, smf):
    _coefficients = ['closed', 'open', 'Brand', 'Brand_closed', 'Brand_open', 'Rating', 'Price', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']
    summary_tablesal = pd.DataFrame(columns=['Variable'] + [f'model_{_i}' for _i in range(1, 5)])
    models_and_results = [('Model1', smf.ols('lgsales ~ closed + open + Brand', data=df_1).fit()), ('Model2', smf.ols('lgsales ~ closed + open + Brand + Brand_closed + Brand_open', data=df_1).fit()), ('Model3', smf.ols('lgsales ~ closed + open + Brand + Brand_closed + Brand_open + Rating + Price', data=df_1).fit()), ('Model4', smf.ols('lgsales ~ closed + open + Brand + Brand_closed + Brand_open + Rating + Price + Year_Dummy + Season_Fall + Season_Spring + Season_Summer', data=df_1).fit())]
    for _coef_name in _coefficients:
        _coef_values = []
        for _model_name, _result in models_and_results:
            _coef_value = _result.params.get(_coef_name, '-')
            if isinstance(_coef_value, (int, float)):
                _coef_value = round(_coef_value, 3)
                _p_value = _result.pvalues.get(_coef_name, 1.0)
                _significance_level = ''
                if _p_value < 0.01:
                    _significance_level = '***'
                elif _p_value < 0.05:
                    _significance_level = '**'
                elif _p_value < 0.1:
                    _significance_level = '*'
                _coef_values.append(f'{_coef_value:.3f}{_significance_level}')
            else:
                _coef_values.append('-')
        summary_tablesal.loc[len(summary_tablesal)] = [_coef_name] + _coef_values
    print('Table 5.1 Preliminary analysis of beta testing and brand effects on Sales - OLS')
    print(summary_tablesal)
    return (models_and_results,)


@app.cell
def _(models_and_results):
    #checking the variable names included in each model
    for name, _result in models_and_results:
        print(f'{name} parameters:')
        print(_result.params.index.tolist())
        print()
    return


@app.cell
def _(df_1, pd, smf):
    _coefficients = ['closed', 'open', 'Brand', 'Brand_closed', 'Brand_open', 'Rating', 'Price', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']
    summary_tablewom = pd.DataFrame(columns=['Variable'] + [f'model_{_i}' for _i in range(1, 5)])
    models_and_results_1 = [('Model1', smf.ols('lgwom ~ closed + open + Brand', data=df_1).fit()), ('Model2', smf.ols('lgwom ~ closed + open + Brand + Brand_closed + Brand_open', data=df_1).fit()), ('Model3', smf.ols('lgwom ~ closed + open + Brand + Brand_closed + Brand_open + Rating + Price', data=df_1).fit()), ('Model4', smf.ols('lgwom ~ closed + open + Brand + Brand_closed + Brand_open + Rating + Price + Year_Dummy + Season_Fall + Season_Spring + Season_Summer', data=df_1).fit())]
    for _coef_name in _coefficients:
        _coef_values = []
        for _model_name, _result in models_and_results_1:
            _coef_value = _result.params.get(_coef_name, '-')
            if isinstance(_coef_value, (int, float)):
                _coef_value = round(_coef_value, 3)
                _p_value = _result.pvalues.get(_coef_name, 1.0)
                _significance_level = ''
                if _p_value < 0.01:
                    _significance_level = '***'
                elif _p_value < 0.05:
                    _significance_level = '**'
                elif _p_value < 0.1:
                    _significance_level = '*'
                _coef_values.append(f'{_coef_value:.3f}{_significance_level}')
            else:
                _coef_values.append('-')
        summary_tablewom.loc[len(summary_tablewom)] = [_coef_name] + _coef_values
    print('Table 5.2 Preliminary analysis of beta testing and brand effects on WOM - OLS')
    print(summary_tablewom)
    return (models_and_results_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>#Moderated Mediation model analysis</b>
    """)
    return


@app.cell
def _(df_1, sm):
    #Test Process Model 8: IV-M + IV-DV (no effects)
    outcome_model8 = sm.OLS.from_formula('lgsales ~ closed + Brand + closed*Brand + open + open*Brand + lgwom', data=df_1)
    mediator_model8 = sm.OLS.from_formula('lgwom ~ closed + Brand + closed*Brand + open + open*Brand', data=df_1)
    # Create a dictionary to specify the moderator(s)
    moderators_dict = {'Brand': 1}
    med8 = sm.stats.Mediation(outcome_model8, mediator_model8, exposure='closed', mediator='lgwom', moderators=moderators_dict).fit()
    med8.summary()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>Instrumenting open and closed Beta via genre-specific expectation of beta (Sales)</b>
    """)
    return


@app.cell
def _(df_1):
    # Group the games by Genre and calculate the genre-specific averages for open and closed beta testing
    genre_grouped = df_1.groupby('Genre').agg({'open': 'mean', 'closed': 'mean'}).reset_index()
    genre_grouped.rename(columns={'open': 'genre_open', 'closed': 'genre_closed'}, inplace=True)
    genre_grouped['genre_open'] = genre_grouped['genre_open'].round(2)
    # Round the values
    genre_grouped['genre_closed'] = genre_grouped['genre_closed'].round(2)
    print('Table 4 Genre-specific Expectation of Open and Closed Beta Testing')
    # Print the summary table
    print(genre_grouped)
    return (genre_grouped,)


@app.cell
def _(df_1, genre_grouped, pd):
    # add genre_apecific averages to the original dataframe as variables
    genre_grouped.rename(columns={'open': 'genre_open', 'closed': 'genre_closed'}, inplace=True)
    df_2 = pd.merge(df_1, genre_grouped, on='Genre', how='left')
    return (df_2,)


@app.cell
def _(df_2):
    # Group by 'Brand' and calculate the average number of Facebook followers
    brand_grouped = df_2.groupby('Brand')['Facebook'].mean().reset_index()
    # Round the average values to two decimals
    brand_grouped['Facebook'] = brand_grouped['Facebook'].round(2)
    print('Facebook followers by Brand')
    # Print the summary table in a readable format
    print(brand_grouped.to_string(index=False))
    return


@app.cell
def _(df_2):
    df2 = df_2.dropna(subset=['Rating'])
    df_2.head()
    return (df2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>Instrumenting open and closed Beta via genre-specific expectation of beta (WOM)</b>
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>#Heckman lasso to account for self-selection</b>
    """)
    return


@app.cell
def _(df2, sm):
    #Heckman lasso to account for self-selection
    #Heckman model for CLOSED beta testing on SALES
    #Table 7.1
    import scipy.stats as stats

    # Step 1: Estimate a Probit Model (Selection Equation)
    selection = df2['closed']
    exogenous = df2[['Facebook', 'genre_closed', 'Price', 'Rating', 'Season_Summer', 'Season_Fall', 'Season_Spring', 'Year_Dummy']]
    selection_model = sm.Probit(selection, exogenous).fit()

    # Step 2: Calculate Heckman Lambda for Each Observation
    probit_coefficients = selection_model.params[['Facebook', 'genre_closed', 'Price', 'Rating', 'Season_Summer', 'Season_Fall', 'Season_Spring', 'Year_Dummy']]
    heckman_lambda = 1 / stats.norm.cdf(exogenous.dot(probit_coefficients))

    # Step 3: Create a New Column for Heckman Lambda in the DataFrame
    df2['Heckman_Lambda'] = heckman_lambda

    # Step 4: Include Heckman Lambda in Your Regression Model
    heckman1 = sm.OLS(df2['lgsales'], df2[['closed', 'Brand', 'Brand_closed', 'Heckman_Lambda']]).fit()

    # Print the results of the regression model with Heckman Lambda
    print(heckman1.summary())
    return selection_model, stats


@app.cell
def _(np, selection_model, stats):
    _probit_params = selection_model.params
    _probit_cov = selection_model.cov_params()
    _null_hypothesis = 'Facebook = genre_closed = Price = Rating = 0'
    test_statistic = _probit_params @ np.linalg.inv(_probit_cov) @ _probit_params.T
    _p_value = 1 - stats.chi2.cdf(test_statistic, df=len(_probit_params))
    print(f'Test Statistic: {test_statistic}')
    print(f'P-Value: {_p_value}')
    print(f'Null Hypothesis: {_null_hypothesis}')
    return (test_statistic,)


@app.cell
def _(df2, sm, stats):
    #Heckman model for OPEN beta testing on SALES
    # Table 7.2 Heckman model for OPEN beta testing on Sales
    # Step 1: Estimate a Probit Model (Selection Equation)
    selection2 = df2['open']
    exogenous2 = df2[['Facebook', 'genre_open', 'Price', 'Rating', 'Season_Summer', 'Season_Fall', 'Season_Spring', 'Year_Dummy']]
    selection_model2 = sm.Probit(selection2, exogenous2).fit()
    # Step 2: Calculate Heckman Lambda for Each Observation
    probit_coefficients2= selection_model2.params[['Facebook', 'genre_open', 'Price', 'Rating', 'Season_Summer', 'Season_Fall', 'Season_Spring', 'Year_Dummy']]
    heckman_lambda2 = 1 / stats.norm.cdf(exogenous2.dot(probit_coefficients2))
    # Step 3: Create a New Column for Heckman Lambda in the DataFrame
    df2['Heckman_Lambda2'] = heckman_lambda2
    # Step 4: Include Heckman Lambda in Your Regression Model
    heckman2 = sm.OLS(df2['lgsales'], df2[['open', 'Brand', 'Brand_open', 'Heckman_Lambda2']]).fit()

    # Print the results of the regression model with Heckman Lambda
    print(heckman2.summary())
    return (selection_model2,)


@app.cell
def _(np, selection_model2, stats, test_statistic):
    #Wald joint test of significance for assumptions
    _probit_params = selection_model2.params
    _probit_cov = selection_model2.cov_params()
    # Define the null hypothesis: all coefficients are jointly equal to zero
    # This implies that the error terms are normally distributed
    _null_hypothesis = 'Facebook = genre_closed = Price = Rating = 0'
    test_statistic2 = _probit_params @ np.linalg.inv(_probit_cov) @ _probit_params.T
    # Calculate the test statistic using the Wald test formula
    _p_value = 1 - stats.chi2.cdf(test_statistic, df=len(_probit_params))
    # Calculate the p-value using the chi-square distribution
    print(f'Test Statistic: {test_statistic2}')
    print(f'P-Value: {_p_value}')
    # Print the test statistic and p-value
    print(f'Null Hypothesis: {_null_hypothesis}')
    return


@app.cell
def _(df2, sm):
    # Table 7.2 Heckman model for CLOSED beta testing on WOM
    heckmanwom = sm.OLS(df2['lgwom'], df2[['closed', 'Brand', 'Brand_closed', 'Heckman_Lambda']]).fit()

    # Print the results of the regression model with Heckman Lambda
    print(heckmanwom.summary())
    return


@app.cell
def _(df2, sm):
    # Table 7.1 Heckman model for OPEN beta testing on WOM
    heckmanwom2 = sm.OLS(df2['lgwom'], df2[['open', 'Brand', 'Brand_open', 'Heckman_Lambda2']]).fit()

    # Print the results of the regression model with Heckman Lambda
    print(heckmanwom2.summary())
    return


@app.cell
def _(df_2):
    import matplotlib.pyplot as plt
    weeks = ['Week1', 'Week2', 'Week3', 'Week4', 'Week5', 'Week6', 'Week7', 'Week8', 'Week9', 'Week10']
    grouped = df_2.groupby('Brand')[weeks].mean()
    grouped = grouped.T
    plt.figure(figsize=(10, 6))
    # Transpose the DataFrame for easier plotting
    plt.plot(grouped.index, grouped[0], marker='o', label='Less known brands')
    plt.plot(grouped.index, grouped[1], marker='o', label='Top-10 publisher brands')
    # Plot the data
    plt.title('Average Sales over the first ten weeks after launch by Brand')
    plt.xlabel('Weeks')
    plt.ylabel('Average Sales')
    plt.legend(title='Brand')
    # Adding titles and labels
    plt.grid(True)
    print('Figure 4. Sales over the first ten weeks after product launch by Brand')
    # Show the plot
    plt.show()
    return (plt,)


@app.cell
def _(df_2, plt):
    weeks_1 = ['Week1', 'Week2', 'Week3', 'Week4', 'Week5', 'Week6', 'Week7', 'Week8', 'Week9', 'Week10']
    grouped_closed = df_2.groupby('closed')[weeks_1].mean()
    grouped_open = df_2.groupby('open')[weeks_1].mean()
    grouped_closed = grouped_closed.T
    # Transpose the DataFrames for easier plotting
    grouped_open = grouped_open.T
    plt.figure(figsize=(10, 6))
    plt.plot(grouped_closed.index, grouped_closed[1], marker='o', label='Closed beta testing')
    # Plot the data
    plt.plot(grouped_open.index, grouped_open[1], marker='o', label='Open beta testing')
    plt.plot(grouped_open.index, grouped_open[0], marker='o', label='No public beta')
    plt.title('Average Sales Over the First Ten Weeks After Launch by Beta Testing Strategy')
    plt.xlabel('Weeks')
    plt.ylabel('Average Sales')
    # Adding titles and labels
    plt.legend(title='Beta Testing Strategy')
    plt.grid(True)
    print('Sales over the first ten weeks after product launch by beta testing strategy')
    # Show the plot
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>#Analyze the effect of beta testing on weekly sales</b>
    """)
    return


@app.cell
def _(df2, np):
    #log-transform weekly sales data
    for _i in range(1, 11):
        _week_col = f'Week{_i}'
        log_week_col = f'lg{_week_col}'
        df2[log_week_col] = np.log1p(df2[_week_col])  # Use np.log1p to handle zero sales values (log(1 + x) instead of log(x))
    # Display the transformed DataFrame
    print(df2.head())
    return


@app.cell
def _(df2, pd, sm):
    #Fit the Heckman model WEEKLY OPEN SALES for each week and store the results
    results = {}
    for _i in range(1, 11):
        _week_col = f'lgWeek{_i}'
        _df2_week = df2.dropna(subset=[_week_col])  # Drop rows with missing values for the current week
        model2 = sm.OLS(_df2_week[_week_col], _df2_week[['open', 'Brand', 'Brand_open', 'Heckman_Lambda2']]).fit()
        results[_week_col] = model2
    _coefficients = ['open', 'Brand', 'Brand_open', 'Heckman_Lambda2']
    weeko_summary_table = pd.DataFrame(columns=['Variable'] + [f'Week{_i}' for _i in range(1, 11)])
    #Create a summary table with WEEKLY OPEN SALES coefficients and significance levels
    for _coef_name in _coefficients:
        _coef_values = []
        for _week_col in results.keys():
            _result = results[_week_col]
            _coef_value = _result.params.get(_coef_name, '-')
            if isinstance(_coef_value, (int, float)):
                _coef_value = round(_coef_value, 3)
                _p_value = _result.pvalues.get(_coef_name, 1.0)
                _significance_level = ''
                if _p_value < 0.01:
                    _significance_level = '***'
                elif _p_value < 0.05:
                    _significance_level = '**'
                elif _p_value < 0.1:
                    _significance_level = '*'
                _coef_values.append(f'{_coef_value:.3f}{_significance_level}')
            else:
                _coef_values.append('-')
        weeko_summary_table.loc[len(weeko_summary_table)] = [_coef_name] + _coef_values
    print('Table 8.2. Effect of Open beta testing on weekly sales')
    print(weeko_summary_table)
    return (results,)


@app.cell
def _(np, plt, results):
    weeks_2 = [f'Week{_i}' for _i in range(1, 11)]
    _coefficients = [results[f'lg{week}'].params['Brand_open'] for week in weeks_2]
    _conf_intervals = [results[f'lg{week}'].conf_int().loc['Brand_open'] for week in weeks_2]
    _lower_bounds = [conf[0] for conf in _conf_intervals]
    _upper_bounds = [conf[1] for conf in _conf_intervals]
    plt.figure(figsize=(10, 6))
    plt.errorbar(weeks_2, _coefficients, yerr=[np.array(_coefficients) - np.array(_lower_bounds), np.array(_upper_bounds) - np.array(_coefficients)], fmt='o', capsize=5)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.xlabel('Week')
    plt.ylabel('Coefficient of Brand_open')
    plt.title('Effect of Brand_open on Weekly Log Sales')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()
    return


@app.cell
def _(df2, pd, results, sm):
    #Fit the WEEKLY CLOSED SALES Heckman model for each week and store the results
    resultsc = {}
    for _i in range(1, 11):
        _week_col = f'lgWeek{_i}'
        _df2_week = df2.dropna(subset=[_week_col])  # Drop rows with missing values for the current week
        model = sm.OLS(_df2_week[_week_col], _df2_week[['closed', 'Brand', 'Brand_closed', 'Heckman_Lambda']]).fit()
        resultsc[_week_col] = model
    _coefficients = ['closed', 'Brand', 'Brand_closed', 'Heckman_Lambda']
    weekc_summary_table = pd.DataFrame(columns=['Variable'] + [f'Week{_i}' for _i in range(1, 11)])
    #Create a summary table with WEEKLY OPEN SALES coefficients and significance levels
    for _coef_name in _coefficients:
        _coef_values = []
        for _week_col in results.keys():
            _result = resultsc[_week_col]
            _coef_value = _result.params.get(_coef_name, '-')
            if isinstance(_coef_value, (int, float)):
                _coef_value = round(_coef_value, 3)
                _p_value = _result.pvalues.get(_coef_name, 1.0)
                _significance_level = ''
                if _p_value < 0.01:
                    _significance_level = '***'
                elif _p_value < 0.05:
                    _significance_level = '**'
                elif _p_value < 0.1:
                    _significance_level = '*'
                _coef_values.append(f'{_coef_value:.3f}{_significance_level}')
            else:
                _coef_values.append('-')
        weekc_summary_table.loc[len(weekc_summary_table)] = [_coef_name] + _coef_values
    print('Table 8.1. Effect of closed beta testing on weekly sales')
    # Display the summary table
    print(weekc_summary_table)
    return (resultsc,)


@app.cell
def _(np, plt, resultsc):
    weeks_3 = [f'Week{_i}' for _i in range(1, 11)]
    _coefficients = [resultsc[f'lg{week}'].params['Brand_closed'] for week in weeks_3]
    _conf_intervals = [resultsc[f'lg{week}'].conf_int().loc['Brand_closed'] for week in weeks_3]
    _lower_bounds = [conf[0] for conf in _conf_intervals]
    _upper_bounds = [conf[1] for conf in _conf_intervals]
    plt.figure(figsize=(10, 6))
    plt.errorbar(weeks_3, _coefficients, yerr=[np.array(_coefficients) - np.array(_lower_bounds), np.array(_upper_bounds) - np.array(_coefficients)], fmt='o', capsize=5)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.xlabel('Week')
    plt.ylabel('Coefficient of Brand:closed')
    plt.title('Effect of Brand:closed on Weekly Log Sales')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.show()
    return (weeks_3,)


@app.cell
def _(plt, results, resultsc, weeks_3, x):
    _coefficients_open = [results[f'lg{week}'].params['open'] for week in weeks_3]
    _conf_intervals_open = [results[f'lg{week}'].conf_int().loc['open'] for week in weeks_3]
    _lower_bounds_open = [conf[0] for conf in _conf_intervals_open]
    _upper_bounds_open = [conf[1] for conf in _conf_intervals_open]
    _coefficients_closed = [resultsc[f'lg{week}'].params['closed'] for week in weeks_3]
    _conf_intervals_closed = [resultsc[f'lg{week}'].conf_int().loc['closed'] for week in weeks_3]
    _lower_bounds_closed = [conf[0] for conf in _conf_intervals_closed]
    _upper_bounds_closed = [conf[1] for conf in _conf_intervals_closed]
    plt.figure(figsize=(12, 8))
    plt.plot(x, _coefficients_open, label='open', color='blue')
    plt.fill_between(x, _lower_bounds_open, _upper_bounds_open, color='blue', alpha=0.2)
    plt.plot(x, _coefficients_closed, label='closed', color='red')
    plt.fill_between(x, _lower_bounds_closed, _upper_bounds_closed, color='red', alpha=0.2)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.xlabel('Week')
    plt.ylabel('log sales coefficient')
    plt.title('Effect of open and closed beta testing on Weekly Log Sales, NON-TOP-10 brands, ten weeks after product launch')
    plt.legend()
    plt.xticks(ticks=x, labels=weeks_3, rotation=45)
    plt.grid(True)
    plt.show()
    return


@app.cell
def _(np, plt, results, resultsc):
    weeks_4 = [f'Week{_i}' for _i in range(1, 11)]
    x = np.arange(1, 11)
    _coefficients_open = [results[f'lg{week}'].params['Brand_open'] for week in weeks_4]
    _conf_intervals_open = [results[f'lg{week}'].conf_int().loc['Brand_open'] for week in weeks_4]
    _lower_bounds_open = [conf[0] for conf in _conf_intervals_open]
    _upper_bounds_open = [conf[1] for conf in _conf_intervals_open]
    _coefficients_closed = [resultsc[f'lg{week}'].params['Brand_closed'] for week in weeks_4]
    _conf_intervals_closed = [resultsc[f'lg{week}'].conf_int().loc['Brand_closed'] for week in weeks_4]
    _lower_bounds_closed = [conf[0] for conf in _conf_intervals_closed]
    _upper_bounds_closed = [conf[1] for conf in _conf_intervals_closed]
    plt.figure(figsize=(12, 8))
    plt.plot(x, _coefficients_open, label='Brand_open', color='blue')
    plt.fill_between(x, _lower_bounds_open, _upper_bounds_open, color='blue', alpha=0.2)
    plt.plot(x, _coefficients_closed, label='Brand_closed', color='red')
    plt.fill_between(x, _lower_bounds_closed, _upper_bounds_closed, color='red', alpha=0.2)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1)
    plt.xlabel('Week')
    plt.ylabel('Coefficient')
    plt.title('Effect of Brand:open and Brand:closed interactions on Weekly Log Sales, TOP-10 brands')
    plt.legend()
    plt.xticks(ticks=x, labels=weeks_4, rotation=45)
    plt.grid(True)
    plt.show()
    return (x,)


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    <b>3SLS estimation for system of equations</b>
    """)
    return


@app.cell
def _(df2):
    #3SLS wih dictionaries OPEN beta
    from linearmodels import IV3SLS
    Sales = {'dependent': df2[['lgsales']], 'exog': df2[['Brand', 'Brand_open', 'Price', 'Rating', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']], 'endog': df2[['open', 'Reviews']], 'instruments': df2[['genre_open', 'Facebook']]}
    WOM = {'dependent': df2[['lgwom']], 'exog': df2[['Brand', 'Brand_open', 'Price', 'Rating', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']], 'endog': df2[['open', 'Sales']], 'instruments': df2[['genre_open', 'Franchise']]}
    _equations = dict(Sales=Sales, WOM=WOM)
    system_3sls = IV3SLS(_equations)
    system_3sls_res = system_3sls.fit(cov_type='unadjusted')
    print('Table 6.1: Relationship between OPEN Beta testing signaling, Brand Equity, and product performance measured by Sales and WOM volume (3SLS estimation)')
    print(system_3sls_res)
    return (IV3SLS,)


@app.cell
def _(df2, np, pd, sm):
    def first_stage_f_stat(endog, exog, instruments):
        X_full = pd.concat([exog, instruments], axis=1)
        model_full = sm.OLS(endog, sm.add_constant(X_full)).fit()
        model_reduced = sm.OLS(endog, sm.add_constant(exog)).fit()  # Combine exog and instruments into one DataFrame
        ssr_full = np.sum(model_full.resid ** 2)
        ssr_reduced = np.sum(model_reduced.resid ** 2)
        num_instruments = instruments.shape[1]  # Fit the first-stage regression model
        num_obs = endog.shape[0]
        num_exog = exog.shape[1]
        numerator = (ssr_reduced - ssr_full) / num_instruments
        denominator = ssr_full / (num_obs - num_exog - num_instruments - 1)  # Calculate the sum of squared residuals for both models
        f_stat = numerator / denominator
        return f_stat
    Y_sales = df2['open']
    X_sales = df2[['Brand', 'Brand_open', 'Price', 'Rating', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']]  # Number of instruments and endogenous regressors
    Z_sales = df2[['genre_open']]
    Y_open_wom = df2['open']
    X_open_wom = df2[['Brand', 'Brand_open', 'Price', 'Rating', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']]
    Z_open_wom = df2[['genre_open']]
    f_stat_open_sales = first_stage_f_stat(Y_sales, X_sales, Z_sales)  # Calculate the F-statistic
    print("First-stage F-statistic for 'open' in Sales equation:", f_stat_open_sales)
    f_stat_open_wom = first_stage_f_stat(Y_open_wom, X_open_wom, Z_open_wom)
    # Prepare the data
    # Calculate the Cragg-Donald F-statistic for each first-stage regression
    print("First-stage F-statistic for 'open' in WOM equation:", f_stat_open_wom)
    return


@app.cell
def _(IV3SLS, df2):
    #3SLS wih dictionaries CLOSED
    Salesc = {'dependent': df2[['lgsales']], 'exog': df2[['Brand', 'Brand_closed', 'Price', 'Rating', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']], 'endog': df2[['closed', 'Reviews']], 'instruments': df2[['genre_closed', 'Facebook']]}
    WOMc = {'dependent': df2[['lgwom']], 'exog': df2[['Brand', 'Brand_closed', 'Price', 'Rating', 'Year_Dummy', 'Season_Fall', 'Season_Spring', 'Season_Summer']], 'endog': df2[['closed', 'Sales']], 'instruments': df2[['genre_closed', 'Franchise']]}
    _equationsc = dict(Salesc=Salesc, WOMc=WOMc)
    system_3slsc = IV3SLS(_equationsc)
    system_3sls_resc = system_3slsc.fit(cov_type='robust')
    print('Table 6.2: Relationship between CLOSED Beta testing signaling, Brand Equity, and product performance measured by Sales and WOM volume (3SLS estimation)')
    print(system_3sls_resc)
    return


@app.cell
def _(df2):
    #GMM estimation with weaker instruments assumptions SALES OPEN
    from linearmodels.system import IVSystemGMM
    _equations = {'Sales': 'lgsales ~ [open ~ genre_open] + Brand + Brand_open + Reviews + Price + Rating + Year_Dummy + Season_Fall + Season_Spring + Season_Summer', 'WOM': 'lgwom ~ open + Brand + Brand_open + [Sales ~ Price + Rating + Year_Dummy + Season_Fall + Season_Spring + Season_Summer]'}
    system_gmm = IVSystemGMM.from_formula(_equations, df2, weight_type='unadjusted')
    system_gmm_res = system_gmm.fit(cov_type='unadjusted')
    # Fit the model
    # Display the results
    print(system_gmm_res)
    return (IVSystemGMM,)


@app.cell
def _(IVSystemGMM, df2):
    #GMM estimation with weaker instruments assumptions SALES CLOSED
    _equationsc = {'Sales': 'lgsales ~ [closed ~ genre_closed] + Brand + Brand_closed + Reviews + Price + Rating + Year_Dummy + Season_Fall + Season_Spring + Season_Summer', 'WOM': 'lgwom ~ closed + Brand + Brand_closed + [Sales ~ Price + Rating + Reviews + Year_Dummy + Season_Fall + Season_Spring + Season_Summer]'}
    system_gmmc = IVSystemGMM.from_formula(_equationsc, df2, weight_type='robust')
    system_gmm_resc = system_gmmc.fit(cov_type='robust')
    print(system_gmm_resc)
    return


@app.cell
def _(mo, np, pd, results, resultsc):
    #Revised weekly summary tables to report parameter estimates, standard errors, numerical p-values without significance stars (Table 8) 
    def build_weekly_inference_table(weekly_results, variable_names):
        weekly_rows = []

        for variable_name in variable_names:
            estimate_row = {"Variable": variable_name, "Statistic": "Estimate"}
            standard_error_row = {"Variable": variable_name, "Statistic": "Std. error"}
            p_value_row = {"Variable": variable_name, "Statistic": "p-value"}

            for week_number in range(1, 11):
                week_label = f"Week{week_number}"
                fitted_result = weekly_results[f"lg{week_label}"]

                estimate_row[week_label] = float(
                    fitted_result.params.get(variable_name, np.nan)
                )
                standard_error_row[week_label] = float(
                    fitted_result.bse.get(variable_name, np.nan)
                )
                p_value_row[week_label] = float(
                    fitted_result.pvalues.get(variable_name, np.nan)
                )

            weekly_rows.extend(
                [estimate_row, standard_error_row, p_value_row]
            )

        return pd.DataFrame(weekly_rows)
 
    weekly_closed_inference_table = build_weekly_inference_table(
        resultsc,
        ["closed", "Brand", "Brand_closed", "Heckman_Lambda"],
    )

    weekly_open_inference_table = build_weekly_inference_table(
        results,
        ["open", "Brand", "Brand_open", "Heckman_Lambda2"],
    )

    mo.ui.table(
        weekly_closed_inference_table,
        label="Effect of closed beta testing on weekly log sales",
        selection=None,
    )

    mo.ui.table(
        weekly_open_inference_table,
        label="Effect of open beta testing on weekly log sales",
        selection=None,
    )
    return


@app.cell
def _(mo, models_and_results, models_and_results_1, np, pd):
    #revised OLS summary to report parameter estimates, standard errors, numerical p-values without significance stars. Round to four decimals (Table 5) 
    def build_four_decimal_regression_table(fitted_models, variable_names):
        revised_rows = []

        for variable_name in variable_names:
            estimate_row = {"Variable": variable_name, "Statistic": "Estimate"}
            standard_error_row = {"Variable": variable_name, "Statistic": "Std. error"}
            p_value_row = {"Variable": variable_name, "Statistic": "p-value"}

            for model_number, (_, fitted_result) in enumerate(fitted_models, start=1):
                model_column = f"model_{model_number}"

                estimate_row[model_column] = fitted_result.params.get(
                    variable_name, np.nan
                )
                standard_error_row[model_column] = fitted_result.bse.get(
                    variable_name, np.nan
                )
                p_value_row[model_column] = fitted_result.pvalues.get(
                    variable_name, np.nan
                )

            revised_rows.extend(
                [estimate_row, standard_error_row, p_value_row]
            )

        return pd.DataFrame(revised_rows).round(4)

    regression_variable_names = [
        "closed",
        "open",
        "Brand",
        "Brand_closed",
        "Brand_open",
        "Rating",
        "Price",
        "Year_Dummy",
        "Season_Fall",
        "Season_Spring",
        "Season_Summer",
    ]

    summary_tablesal_revised = build_four_decimal_regression_table(
        models_and_results,
        regression_variable_names,
    )

    summary_tablewom_revised = build_four_decimal_regression_table(
        models_and_results_1,
        regression_variable_names,
    )

    mo.ui.table(
        summary_tablesal_revised,
        label="Beta testing and brand effects on log sales",
        selection=None,
    )

    mo.ui.table(
        summary_tablewom_revised,
        label="Beta testing and brand effects on log word of mouth",
        selection=None,
    )
    return


if __name__ == "__main__":
    app.run()
