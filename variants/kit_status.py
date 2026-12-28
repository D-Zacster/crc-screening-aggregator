"""Local screening data aggregation. Historical research code for synthetic examples only.

Original application by Zachary C.W. Barrett, 2022.
University of Oklahoma Health Sciences Center.
Portfolio copy with site identifiers removed and portability updates.
"""

import logging
import os
import traceback
from datetime import date, timedelta

import numpy as np
import pandas as pd
from dateutil import relativedelta as rd
from lifelines import KaplanMeierFitter


def load_meta_data():
    # Dependencies are dictionaries where the key is the variable name and the associated value is a function
    # which evaluates to a True or False to indicate a missing value. For instance, if we are determining
    # whether a patient is has a missing value for age, we check if Date of Birth is *not* a date (in this case
    # using pd.isnull(date of birth)). If this evaluates to True (the date of birth is not a date), then the
    # string "Missing" should be entered into the cell.

    # Dependency criteria for missing values by variable of interest:
    # Eligible:             Date of Birth/Age not present
    # Current:              No way to know in current dataset. Would have to know if missing prior colo or fit dates.
    # FIT sent:             FIT sent date present but missing Y/N
    # FIT sent date:        FIT sent Y present but no date
    # FIT return:           FIT return date present but missing Y/N
    # FIT return date:      FIT return Y/N present but no date
    # Comm mode:            FIT result P present but no comm mode
    # FIT result:           FIT return Y, FIT return date, or FIT result date present but no result
    # FIT result date:      FIT return Y, FIT return date, or FIT result P/N present but no date
    # Ref for colo:         FIT result P or ref for colo date present but no ref for colo
    # Ref for colo date:    FIT result P or ref for colo Y present but no ref for colo
    # Why colo incomplete:  Ref for colo Y or ref for colo date present but no why colo incomplete
    # Colo completed:       Ref for colo Y, colo ref date, or colo completed date present but no colo completed
    # Colo completed date:  Ref for colo Y, colo ref date, or colo completed Y present but no colo completed date
    # Colo result:          Colo completed Y, colo completed date, or colo result date present but no colo result
    # Colo result date:     Colo completed Y, colo completed date, or colo result Y present but no colo result date
    # Ref for treat:        Colo result P/A or ref for treat date present but no ref for treat
    # Ref for treat date:   Colo result P/A or ref for treat Y present but no ref for treat date
    # Treat started:        Ref for treat Y, ref for treat date, or treat started date present but no treat started
    # Treat started date:   Ref for treat Y, ref for treat date, or treat started Y present but no treat started date
    # Treat outcome:        Treat started Y or treat started date but no treat outcome
    meta = {
        "Date of birth": {
            "Original name": "DOB",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {},
        },
        "Age": {
            "Original name": "Age",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": False,
            "Dependencies": {"Date of birth": lambda x: pd.isnull(x)},
        },
        "Age group": {
            "Original name": "Age group",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": False,
            "Dependencies": {"Age": lambda x: x == "Missing"},
        },
        "Gender": {
            "Original name": "Patient Gender",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": False,
            "Dependencies": {"Age": lambda x: x == "Missing"},
        },
        "Eligible": {
            "Original name": "Eligible",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Age": lambda x: x == "Missing"},
            "Column title": "Eligibility status",
        },
        "FK Status": {
            "Original name": "FK Status",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Age": lambda x: x == "Missing"},
            "Column title": "FIT kit mailed or handed out in-clinic",
        },
        # "Current":{
        #     "Original name":"Current",
        #     "Aggregate var":True,
        #     "Include in groupby":True,
        #     "Date var":False,
        #     "Dependencies":{},
        #     "Column title":"Current status"
        #     },
        "Was FIT kit sent for current due screening": {
            "Original name": "Was FIT kit sent for current due screening",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Date FIT Kit Sent for current due screening": lambda x: ~pd.isnull(x)},
        },
        "Date FIT Kit Sent for current due screening": {
            "Original name": "Date FIT Kit Sent for current due screening",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"Was FIT kit sent for current due screening": lambda x: x == "Y"},
        },
        "Was completed FIT kit returned": {
            "Original name": "Was completed FIT kit returned",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Was completed FIT kit returned among mailed FIT kit recipients": {
            "Original name": "Was completed FIT kit returned among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Date FIT Kit Returned": {
            "Original name": "Date FIT Kit Returned",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"Was completed FIT kit returned": lambda x: x == "Y"},
        },
        "FIT test results": {
            "Original name": "FIT test results",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Date of FIT test results": lambda x: ~pd.isnull(x)},
        },
        "FIT test results among mailed FIT kit recipients": {
            "Original name": "FIT test results among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Date of FIT test results": lambda x: ~pd.isnull(x)},
        },
        "Date of FIT test results": {
            "Original name": "Date of FIT test results",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"FIT test results": lambda x: ~pd.isnull(x)},
        },
        "Mode of Communication": {
            "Original name": "Mode of Communication",
            "Aggregate var": True,
            "Include in groupby": False,
            "Groupby variables": [],
            "Date var": False,
            "Dependencies": {"FIT test results": lambda x: x == "P"},
        },
        "Referred for colonoscopy": {
            "Original name": "Referred for colonoscopy",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Referred for colonoscopy among mailed FIT kit recipients": {
            "Original name": "Referred for colonoscopy among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Referred for colonoscopy after positive FIT test": {
            "Original name": "Referred for Colonoscopy after positive FIT test",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Referred for colonoscopy after positive FIT test among mailed FIT kit recipients": {
            "Original name": "Referred for colonoscopy after positive FIT test among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Date referred for colonoscopy": {
            "Original name": "Date referred for colonoscopy",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"Referred for colonoscopy": lambda x: x == "Y"},
        },
        "Was colonoscopy completed": {
            "Original name": "Was colonoscopy completed",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Date completed colonoscopy": lambda x: ~pd.isnull(x)},
        },
        "Completed colonoscopy among mailed FIT kit recipients": {
            "Original name": "Completed colonoscopy among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Completed colonoscopy after positive FIT test": {
            "Original name": "Completed Colonoscopy after positive FIT test",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Completed colonoscopy after positive FIT test among mailed FIT kit recipients": {
            "Original name": "Completed colonoscopy after positive FIT test among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        # "Reason colonoscopy not completed":{
        #     "Original name":"Reason Colonoscopy Refused",
        #     "Aggregate var":True,
        #     "Include in groupby":False,
        #     "Date var":False,
        #     "Dependencies":{"Was colonoscopy completed":lambda x: x=="N"},
        #     "Groupby variables":[]
        # },
        # "Reason colonoscopy not completed after positive FIT test":{
        #     "Original name":"Reason colonoscopy not completed after positive FIT test",
        #     "Aggregate var":True,
        #     "Include in groupby":False,
        #     "Date var":False,
        #     "Dependencies":{},
        #     "Groupby variables":[]
        # },
        "Date completed colonoscopy": {
            "Original name": "Date completed colonoscopy",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"Was colonoscopy completed": lambda x: x == "Y"},
        },
        "Colonoscopy result": {
            "Original name": "Colonoscopy result",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Was colonoscopy completed": lambda x: x == "Y"},
        },
        "Colonoscopy result among mailed FIT kit recipients": {
            "Original name": "Colonoscopy result among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Colonoscopy result after positive FIT test": {
            "Original name": "Colonoscopy result after positive FIT test",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Colonoscopy result after positive FIT test among mailed FIT kit recipients": {
            "Original name": "Colonoscopy result after positive FIT test among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Referred to treatment": {
            "Original name": "Referred to treatment",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Date referred to treatment": lambda x: ~pd.isnull(x)},
        },
        "Referred to treatment among mailed FIT kit recipients": {
            "Original name": "Referred to treatment among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Referred to treatment after positive FIT test": {
            "Original name": "Referred to treatment after positive FIT test",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Referred to treatment after positive FIT test among mailed FIT kit recipients": {
            "Original name": "Referred to treatment after positive FIT test among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Date referred to treatment": {
            "Original name": "Date referred to treatment",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"Referred to treatment": lambda x: x == "Y"},
        },
        "Treatment initiated": {
            "Original name": "Treatment initiated",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {"Date of treatment initiation": lambda x: ~pd.isnull(x)},
        },
        "Date of treatment initiation": {
            "Original name": "Date of treatment initiation",
            "Aggregate var": False,
            "Include in groupby": False,
            "Date var": True,
            "Dependencies": {"Treatment initiated": lambda x: x == "Y"},
        },
        "Treatment outcome": {
            "Original name": "Treatment outcome",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Treatment outcome among mailed FIT kit recipients": {
            "Original name": "Treatment outcome among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Treatment outcome after positive FIT test": {
            "Original name": "Treatment outcome after positive FIT test",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
        "Treatment outcome after positive FIT test among mailed FIT kit recipients": {
            "Original name": "Treatment outcome after positive FIT test among mailed FIT kit recipients",
            "Aggregate var": True,
            "Include in groupby": True,
            "Date var": False,
            "Dependencies": {},
        },
    }
    return meta


def load_time_to_event_meta_data():
    meta = {
        "Overall time from positive FIT to colonoscopy referral": {
            "Analysis name": "Overall time from positive FIT to colonoscopy referral",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date referred for colonoscopy",
            # When all the censor function boolean values are true, that cell needs to have the censor value
            "Censor functions": {
                "FIT test results": lambda x: (
                    x == "P"
                ),  # boolean vector that says if the column data["Fit test results"] has "P" (True) or not (False)
                "Date referred for colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all missing referrals regardless of whether they were referred ("Referred for colonoscopy"=="N")
            "Censor time": 30,
            "Strata variables": [],
        },
        "Time from positive FIT to colonoscopy referral by age group": {
            "Analysis name": "Time from positive FIT to colonoscopy referral",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date referred for colonoscopy",
            # When all the censor function boolean values are true, that cell needs to have the censor value
            "Censor functions": {
                "FIT test results": lambda x: (
                    x == "P"
                ),  # boolean vector that says if the column data["Fit test results"] has "P" (True) or not (False)
                "Date referred for colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all missing referrals regardless of whether they were referred ("Referred for colonoscopy"=="N")
            "Censor time": 30,
            "Strata variables": ["Age group"],
        },
        "Time from positive FIT to colonoscopy referral by gender": {
            "Analysis name": "Time from positive FIT to colonoscopy referral",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date referred for colonoscopy",
            # When all the censor function boolean values are true, that cell needs to have the censor value
            "Censor functions": {
                "FIT test results": lambda x: (
                    x == "P"
                ),  # boolean vector that says if the column data["Fit test results"] has "P" (True) or not (False)
                "Date referred for colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all missing referrals regardless of whether they were referred ("Referred for colonoscopy"=="N")
            "Censor time": 30,
            "Strata variables": ["Gender"],
        },
        "Time from positive FIT to colonoscopy referral by age group and gender": {
            "Analysis name": "Time from positive FIT to colonoscopy referral",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date referred for colonoscopy",
            # When all the censor function boolean values are true, that cell needs to have the censor value
            "Censor functions": {
                "FIT test results": lambda x: (
                    x == "P"
                ),  # boolean vector that says if the column data["Fit test results"] has "P" (True) or not (False)
                "Date referred for colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all missing referrals regardless of whether they were referred ("Referred for colonoscopy"=="N")
            "Censor time": 30,
            "Strata variables": ["Age group", "Gender"],
        },
        "Overall time from positive FIT to colonoscopy completion": {
            "Analysis name": "Overall time from positive FIT to colonoscopy completion",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date completed colonoscopy",
            "Censor functions": {
                "FIT test results": lambda x: x == "P",
                "Date completed colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all incomplete regardless of whether they were referred ("Colonoscopy complete"=="N")
            "Censor time": 180,
            "Strata variables": [],
        },
        "Time from positive FIT to colonoscopy completion by age group": {
            "Analysis name": "Time from positive FIT to colonoscopy completion",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date completed colonoscopy",
            "Censor functions": {
                "FIT test results": lambda x: x == "P",
                "Date completed colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all incomplete regardless of whether they were referred ("Colonoscopy complete"=="N")
            "Censor time": 180,
            "Strata variables": ["Age group"],
        },
        "Time from positive FIT to colonoscopy completion by gender": {
            "Analysis name": "Time from positive FIT to colonoscopy completion",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date completed colonoscopy",
            "Censor functions": {
                "FIT test results": lambda x: x == "P",
                "Date completed colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all incomplete regardless of whether they were referred ("Colonoscopy complete"=="N")
            "Censor time": 180,
            "Strata variables": ["Gender"],
        },
        "Time from positive FIT to colonoscopy completion by age group and gender": {
            "Analysis name": "Time from positive FIT to colonoscopy completion",
            "Start date variable": "Date of FIT test results",
            "End date variable": "Date completed colonoscopy",
            "Censor functions": {
                "FIT test results": lambda x: x == "P",
                "Date completed colonoscopy": lambda x: pd.isnull(x),
            },
            # censoring all incomplete regardless of whether they were referred ("Colonoscopy complete"=="N")
            "Censor time": 180,
            "Strata variables": ["Age group", "Gender"],
        },
        "Overall time from CRC diagnosis to treatment initiation": {
            "Analysis name": "Overall time from CRC diagnosis to treatment initiation",
            "Start date variable": "Date completed colonoscopy",
            "End date variable": "Date of treatment initiation",
            # Preserve the effective second condition from the historical duplicate key.
            "Censor functions": {
                "Colonoscopy result": lambda x: ~pd.isnull(x),
                "Date of treatment initiation": lambda x: pd.isnull(x),
            },
            # censoring all missing dates regardless of whether they were referred ("Referred for treatment"=="N")
            "Censor time": 180,
            "Strata variables": [],
        },
        "Time from CRC diagnosis to treatment initiation by age group": {
            "Analysis name": "Time from CRC diagnosis to treatment initiation",
            "Start date variable": "Date completed colonoscopy",
            "End date variable": "Date of treatment initiation",
            # Preserve the effective second condition from the historical duplicate key.
            "Censor functions": {
                "Colonoscopy result": lambda x: ~pd.isnull(x),
                "Date of treatment initiation": lambda x: pd.isnull(x),
            },
            # censoring all missing dates regardless of whether they were referred ("Referred for treatment"=="N")
            "Censor time": 180,
            "Strata variables": ["Age group"],
        },
        "Time from CRC diagnosis to treatment initiation by gender": {
            "Analysis name": "Time from CRC diagnosis to treatment initiation",
            "Start date variable": "Date completed colonoscopy",
            "End date variable": "Date of treatment initiation",
            # Preserve the effective second condition from the historical duplicate key.
            "Censor functions": {
                "Colonoscopy result": lambda x: ~pd.isnull(x),
                "Date of treatment initiation": lambda x: pd.isnull(x),
            },
            # censoring all missing dates regardless of whether they were referred ("Referred for treatment"=="N")
            "Censor time": 180,
            "Strata variables": ["Gender"],
        },
        "Time from CRC diagnosis to treatment initiation by age group and gender": {
            "Analysis name": "Time from CRC diagnosis to treatment initiation",
            "Start date variable": "Date completed colonoscopy",
            "End date variable": "Date of treatment initiation",
            # Preserve the effective second condition from the historical duplicate key.
            "Censor functions": {
                "Colonoscopy result": lambda x: ~pd.isnull(x),
                "Date of treatment initiation": lambda x: pd.isnull(x),
            },
            # censoring all missing dates regardless of whether they were referred ("Referred for treatment"=="N")
            "Censor time": 180,
            "Strata variables": ["Age group", "Gender"],
        },
    }

    return meta
    # meta = {
    #         "Time from positive FIT to colonoscopy referral":{
    #             "Analysis name":"Median time from positive fit to colonoscopy referral",
    #             "Start date variable":"Date of FIT test results",
    #             "End date variable":"Date referred for colonoscopy",
    #             # When all the censor function boolean values are true, that cell needs to have the censor value
    #             "Censor functions":{"FIT test results":lambda x: x == "P", # boolean vector that says if the column data["Fit test results"] has "P" (True) or not (False)
    #                                 "Date referred for colonoscopy":lambda x: pd.isnull(x)},
    #                                 # censoring all missing referrals regardless of whether they were referred ("Referred for colonoscopy"=="N")
    #             "Censor time":30
    #         },
    #         "Time from positive FIT to colonoscopy completion":{
    #             "Analysis name":"Median time from positive fit to colonoscopy completion",
    #             "Start date variable":"Date of FIT test results",
    #             "End date variable":"Date completed colonoscopy",
    #             "Censor functions":{"FIT test results":lambda x: x == "P",
    #                                 "Date completed colonoscopy":lambda x: pd.isnull(x)},
    #                                 # censoring all incomplete regardless of whether they were referred ("Colonoscopy complete"=="N")
    #             "Censor time":180
    #         },
    #         "Time from CRC diagnosis to treatment initiation":{
    #             "Analysis name":"Median time from CRC diagnosis to treatment initiation",
    #             "Start date variable":"Date completed colonoscopy",
    #             "End date variable":"Date of treatment initiation",
    #             "Censor functions":{"Colonoscopy result":lambda x: x!="N",
    #                                 "Colonoscopy result":lambda x: ~pd.isnull(x),
    #                                 "Date of treatment initiation":lambda x: pd.isnull(x)},
    #                                 # censoring all missing dates regardless of whether they were referred ("Referred for treatment"=="N")
    #             "Censor time":180
    #         }
    #     }

    # return meta


def mark_missing(in_dataframe, meta_data):
    for var_of_interest, parameters in meta_data.items():
        if parameters["Dependencies"]:
            for depender_var, value_function in parameters["Dependencies"].items():
                null_var_indicies = pd.isnull(in_dataframe[var_of_interest])
                null_value_indicies = value_function(in_dataframe[depender_var])
                # missing_value_indicies = np.logical_and(null_var_indicies, null_value_indicies)
                if parameters["Date var"]:
                    mask = np.logical_and(null_var_indicies, null_value_indicies)
                    if mask.any():
                        in_dataframe[var_of_interest] = in_dataframe[var_of_interest].astype(object)
                        in_dataframe.loc[mask, var_of_interest] = "Missing"
                else:
                    in_dataframe[var_of_interest] = np.where(
                        np.logical_and(null_var_indicies, null_value_indicies),
                        "Missing",
                        in_dataframe[var_of_interest],
                    )

    return in_dataframe


def aggregate_groups(in_dataframe, meta_data):
    # dataset must be a dataframe
    # variable_of_interest must be a string
    # extra_groupby_variable must be a string
    # return a list of groupby dataframes
    all_dfs = []
    aggregate_constant = "Patient ID"
    aggregate_function = {aggregate_constant: ["count"]}

    for variable_of_interest, parameters in meta_data.items():
        if parameters["Aggregate var"]:
            df_list = []
            if "Groupby variables" in parameters.keys():
                groupby_variables = [list(group) for group in parameters["Groupby variables"]]
            else:
                groupby_variables = [["Gender"], ["Age group"], ["Gender", "Age group"]]

            if parameters["Include in groupby"]:
                groupby_variables.insert(0, [])
                [elem.insert(len(elem), variable_of_interest) for elem in groupby_variables]
            else:
                groupby_variables.insert(0, [variable_of_interest])

            # Replace column name. Take from meta-data if it exists.
            if "Column title" in parameters.keys():
                title = parameters["Column title"]
            else:
                title = variable_of_interest

            valid_data = in_dataframe.loc[
                (~in_dataframe[variable_of_interest].isnull())
                & (in_dataframe[variable_of_interest] != "nan")
            ]
            [
                df_list.append(
                    valid_data.groupby(group).aggregate(func=aggregate_function).droplevel(0, axis=1)
                )
                for group in groupby_variables
            ]
            df_list = [
                pd.concat(
                    [df, (df["count"] / sum(df["count"])).rename("percent")],
                    axis=1,
                )
                for df in df_list
            ]
            for df in df_list:
                df.title = title
            # df_list = [df.rename(columns={aggregate_constant:""}) for df in df_list]
            # df_list = [df.rename_axis([column_title],inplace=True) for df in df_list if isinstance(df_list[1].index,pd.MultiIndex)] Struggling because of weird indexing
            all_dfs.append(df_list)

    all_dfs = sum(all_dfs, [])

    return all_dfs


def time_to_event(in_dataframe, survival_meta_data):
    time_to_event_dict = {}
    dates_df = pd.DataFrame()
    in_dataframe = in_dataframe[
        in_dataframe["FK Status"] == "MAILED"
    ].copy()  # restrict to mailed fit kits only
    for key, value in survival_meta_data.items():
        if (
            len(value["Strata variables"]) == 0
        ):  # when there are no strata variables, run kmf on all the data
            analysis_name = value["Analysis name"]
            in_dataframe[key] = (
                in_dataframe[value["End date variable"]] - in_dataframe[value["Start date variable"]]
            ).dt.days
            in_dataframe.loc[in_dataframe[key] < 0, key] = (
                np.nan
            )  # excludes negative time values where a result happened before the triggering event
            censor_indicies = sum(
                [
                    function(in_dataframe[variable])
                    for (variable, function) in value["Censor functions"].items()
                ]
            ) == len(value["Censor functions"])
            in_dataframe.loc[censor_indicies, key] = value["Censor time"]
            current_kmf = KaplanMeierFitter()
            duration = in_dataframe[key].loc[~in_dataframe[key].isnull()]
            observed = (
                in_dataframe[value["End date variable"]]
                .apply(lambda x: isinstance(x, pd.Timestamp))
                .loc[~in_dataframe[key].isnull()]
            )
            if len(duration) == 0 or len(observed) == 0:
                time_to_event_dict[key] = {"1st Quartile": None, "Median": None, "3rd Quartile": None}
            else:
                current_kmf.fit(duration, event_observed=observed)
                survival_function = current_kmf.survival_function_.reset_index()
                try:
                    quartile_1 = min(
                        survival_function.loc[survival_function["KM_estimate"] <= 0.75, "timeline"]
                    )
                except:
                    quartile_1 = None
                median = current_kmf.median_survival_time_
                try:
                    quartile_3 = min(
                        survival_function.loc[survival_function["KM_estimate"] <= 0.25, "timeline"]
                    )
                except:
                    quartile_3 = None
                time_to_event_dict[key] = {
                    "1st Quartile": quartile_1,
                    "Median": median,
                    "3rd Quartile": quartile_3,
                }
                # use current_kmf.survival_function_ to get quantiles. smallest timeline value with: q1 <= 0.75, q2 <= 0.5, q3 <= 0.25

        elif (
            len(value["Strata variables"]) == 1
        ):  # when there is one strata variable run analysis for each category in the variable
            var = value["Strata variables"][0]
            groups = in_dataframe[var].unique()
            for group in groups:
                analysis_df = in_dataframe[in_dataframe[var] == group].copy()
                analysis_name = " ".join([value["Analysis name"], "for", var, group])
                analysis_df[key] = (
                    analysis_df[value["End date variable"]] - analysis_df[value["Start date variable"]]
                ).dt.days
                analysis_df.loc[analysis_df[key] < 0, key] = (
                    np.nan
                )  # excludes negative time values where a result happened before the triggering event
                censor_indicies = sum(
                    [
                        function(analysis_df[variable])
                        for (variable, function) in value["Censor functions"].items()
                    ]
                ) == len(value["Censor functions"])
                analysis_df.loc[censor_indicies, key] = value["Censor time"]
                current_kmf = KaplanMeierFitter()
                duration = analysis_df[key].loc[~analysis_df[key].isnull()]
                observed = (
                    analysis_df[value["End date variable"]]
                    .apply(lambda x: isinstance(x, pd.Timestamp))
                    .loc[~analysis_df[key].isnull()]
                )
                if len(duration) == 0 or len(observed) == 0:
                    time_to_event_dict[analysis_name] = {
                        "1st Quartile": None,
                        "Median": None,
                        "3rd Quartile": None,
                    }
                else:
                    # TODO Run a kmf for each variable in var. If var is empty, just run on the whole dataset
                    current_kmf.fit(duration, event_observed=observed)
                    survival_function = current_kmf.survival_function_.reset_index()
                    try:
                        quartile_1 = min(
                            survival_function.loc[survival_function["KM_estimate"] <= 0.75, "timeline"]
                        )
                    except:
                        quartile_1 = None
                    median = current_kmf.median_survival_time_
                    try:
                        quartile_3 = min(
                            survival_function.loc[survival_function["KM_estimate"] <= 0.25, "timeline"]
                        )
                    except:
                        quartile_3 = None
                    time_to_event_dict[analysis_name] = {
                        "1st Quartile": quartile_1,
                        "Median": median,
                        "3rd Quartile": quartile_3,
                    }
                    # use current_kmf.survival_function_ to get quantiles. smallest timeline value with: q1 <= 0.75, q2 <= 0.5, q3 <= 0.25

        elif (
            len(value["Strata variables"]) == 2
        ):  # when there are two strata variables, run analysis for each category combination among the variables
            var1 = value["Strata variables"][0]
            var2 = value["Strata variables"][1]
            groups1 = in_dataframe[var1].unique()
            groups2 = in_dataframe[var2].unique()
            combinations = pd.DataFrame(groups1, columns=[var1]).merge(
                pd.DataFrame(groups2, columns=[var2]), how="cross"
            )
            for combo_num in range(0, len(combinations)):
                group1 = combinations[var1][combo_num]
                group2 = combinations[var2][combo_num]
                analysis_name = " ".join(
                    [value["Analysis name"], "for", var1, group1, "and", var2, group2]
                )
                analysis_df = in_dataframe[
                    (in_dataframe[var1] == group1) & (in_dataframe[var2] == group2)
                ].copy()
                analysis_df[key] = (
                    analysis_df[value["End date variable"]] - analysis_df[value["Start date variable"]]
                ).dt.days
                analysis_df.loc[analysis_df[key] < 0, key] = (
                    np.nan
                )  # excludes negative time values where a result happened before the triggering event
                censor_indicies = sum(
                    [
                        function(analysis_df[variable])
                        for (variable, function) in value["Censor functions"].items()
                    ]
                ) == len(value["Censor functions"])
                analysis_df.loc[censor_indicies, key] = value["Censor time"]
                current_kmf = KaplanMeierFitter()
                duration = analysis_df[key].loc[~analysis_df[key].isnull()]
                observed = (
                    analysis_df[value["End date variable"]]
                    .apply(lambda x: isinstance(x, pd.Timestamp))
                    .loc[~analysis_df[key].isnull()]
                )
                if len(duration) == 0 or len(observed) == 0:
                    time_to_event_dict[analysis_name] = {
                        "1st Quartile": None,
                        "Median": None,
                        "3rd Quartile": None,
                    }
                else:
                    # TODO Run a kmf for each variable in var. If var is empty, just run on the whole dataset
                    current_kmf.fit(duration, event_observed=observed)
                    survival_function = current_kmf.survival_function_.reset_index()
                    try:
                        quartile_1 = min(
                            survival_function.loc[survival_function["KM_estimate"] <= 0.75, "timeline"]
                        )
                    except:
                        quartile_1 = None
                    median = current_kmf.median_survival_time_
                    try:
                        quartile_3 = min(
                            survival_function.loc[survival_function["KM_estimate"] <= 0.25, "timeline"]
                        )
                    except:
                        quartile_3 = None
                    time_to_event_dict[analysis_name] = {
                        "1st Quartile": quartile_1,
                        "Median": median,
                        "3rd Quartile": quartile_3,
                    }
                    # use current_kmf.survival_function_ to get quantiles. smallest timeline value with: q1 <= 0.75, q2 <= 0.5, q3 <= 0.25

    try:
        survival_df = pd.DataFrame.from_dict(time_to_event_dict, orient="index")
    except:
        survival_df = pd.DataFrame()

    survival_df.title = "Time to event analyses for mailed fit kit recipients (days)"

    return survival_df, dates_df
    # time_to_event_dict = {}
    # dates_df = pd.DataFrame()
    # for (key,value) in survival_meta_data.items():
    #         in_dataframe[key] = (in_dataframe[value["End date variable"]] - in_dataframe[value["Start date variable"]]).dt.days
    #         in_dataframe.loc[in_dataframe[key]<0, key] = np.nan #excludes negative time values where a result happened before the triggering event
    #         censor_indicies = sum([function(in_dataframe[variable]) for (variable,function) in value["Censor functions"].items()])==len(value["Censor functions"])
    #         in_dataframe.loc[censor_indicies, key] = value["Censor time"]
    #         current_kmf = KaplanMeierFitter()
    #         duration = in_dataframe[key].loc[~in_dataframe[key].isnull()]
    #         observed = in_dataframe[value["End date variable"]].apply(lambda x: isinstance(x,pd.Timestamp)).loc[~in_dataframe[key].isnull()]
    #         if len(duration)==0 or len(observed)==0:
    #             time_to_event_dict[value["Analysis name"]] = ("NA")
    #         else:
    #             current_kmf.fit(duration,event_observed=observed)
    #             survival_function = current_kmf.survival_function_.reset_index()
    #             try:
    #                 quartile_1 = min(survival_function.loc[survival_function["KM_estimate"]<=0.75,"timeline"])
    #             except:
    #                 quartile_1 = None
    #             median = current_kmf.median_survival_time_
    #             try:
    #                 quartile_3 = min(survival_function.loc[survival_function["KM_estimate"]<=0.25,"timeline"])
    #             except:
    #                 quartile_3 = None
    #             time_to_event_dict[value["Analysis name"]] = {"1st Quartile":quartile_1, "Median":median, "3rd Quartile":quartile_3}
    #             # use current_kmf.survival_function_ to get quantiles. smallest timeline value with: q1 <= 0.75, q2 <= 0.5, q3 <= 0.25

    #         dates_df.insert(0,
    #                         value["Start date variable"],
    #                         in_dataframe[value["Start date variable"]],
    #                         allow_duplicates=True)
    #         dates_df.insert(1,
    #                         value["End date variable"],
    #                         in_dataframe[value["End date variable"]],
    #                         allow_duplicates=True)
    #         dates_df.title="Dates"

    # try:
    #     survival_df = pd.DataFrame.from_dict(time_to_event_dict,
    #                                             orient="index")
    # except:
    #     survival_df = pd.DataFrame()
    # survival_df.title = "Time to event analyses (days)"

    # return survival_df, dates_df


def replace_var_names(in_dataframe, meta_data):
    ### Change names that need changing:
    # find variable names from data frame in source column var and change to
    # corresponding name in target column names var
    # loop through meta_data to change all the names that appear in each dict
    rename_dict = {
        parameters["Original name"]: var_name for (var_name, parameters) in meta_data.items()
    }
    in_dataframe = in_dataframe.rename(columns=rename_dict)
    return in_dataframe


def crash_rpt(error_summary="Unable to process this file"):
    messagebox.showerror(
        "Error", error_summary + ". Check the synthetic input format and file permissions."
    )


def age(born, query_date=date.today()):
    query_date = intervention_start_date
    try:
        if pd.isnull(born):
            return
        else:
            # Month-wise age calculation. A person born on March 10, 1962 will be
            # marked as 59 in Feb of 2022 but 60 in March of 2022.
            return query_date.year - born.year - (query_date.month < born.month)
    except Exception as e:
        logger.error(str(e))
        logger.error(traceback.format_exc())
        crash_rpt()


def current(in_row, query_date=date.today()):
    # returns true if current and false if not current
    try:
        previous_fit_date = in_row["Date of most recent FIT test PRIOR TO current due screening"]
        previous_colo_date = in_row["Date of most recent colonoscopy PRIOR TO current due screening"]

        # The code below assumes a person is current until 12 months after
        # their last fit test or 120 months after their last colonoscopy.
        # Example: Someone who completed a fit test anytime in March 2021 is no longer
        # current on April 1, 2022 (12 months later, after March).
        if in_row["Age"] < minimum_age:
            current = "NA"
        elif not (isinstance(previous_colo_date, pd._libs.tslibs.nattype.NaTType)):
            current = (
                query_date.year
                - previous_colo_date.year
                - (query_date.month < previous_colo_date.month)
                < 10
            )
        elif not (isinstance(previous_fit_date, pd._libs.tslibs.nattype.NaTType)):
            current = (
                query_date.year - previous_fit_date.year - (query_date.month < previous_fit_date.month)
                < 1
            )
        else:
            current = False

        # Change the < above to <= if their current status should expire prior to
        # the same month.
        # Example: Someone who completed a fit test anytime in March 2021 would no longer
        # be current on March 1, 2022 (12 months later).

        return current
    except Exception as e:
        logger.error(str(e))
        logger.error(traceback.format_exc())
        crash_rpt("Unable to check screening status")
        return


def check_months(birth_months, start_date, end_date):
    # birth_months is a dataframe column
    # start_date and end_date are pandas timestamp objects
    current_month = start_date.month
    current_date = start_date
    included_months = []
    while current_date < end_date:
        included_months.append(current_month)
        current_month += 1
        if current_month > 12:
            current_month = 1
        current_date = current_date + rd.relativedelta(months=1)

    relevant_indicies = birth_months.map(lambda x: x in included_months)
    return relevant_indicies


def load_file():
    try:
        global data
        global filepath
        global working_dir
        filetypes = (("All files", "*.*"), ("csv files", "*.csv"), ("excel files", "*.xlsx"))
        filepath = fd.askopenfilename(
            title="Choose Input Dataset", initialdir=current_dir, filetypes=filetypes
        )
        if not filepath:
            file_path_text.set("Current File: No file selected")
            return
        file_path_text.set("Current File: " + os.path.basename(filepath))
        working_dir = os.path.dirname(filepath)
        meta_data = load_meta_data()
        date_cols = list(
            {
                parameters["Original name"]
                for (var_name, parameters) in meta_data.items()
                if parameters["Date var"] == True
            }
        )
        file_type = os.path.splitext(filepath)[1].lower()
        if file_type == ".csv":
            source = pd.read_csv(filepath)
        elif file_type == ".xlsx":
            source = pd.read_excel(filepath, sheet_name="CRC Combined Sheet")
        else:
            messagebox.showerror("Error", "Select a CSV or XLSX file.")
            return
        for column in date_cols:
            source[column] = pd.to_datetime(source[column], errors="raise")
        data = source
        save_file_btn["state"] = DISABLED
        process_data_btn["state"] = NORMAL

    except Exception as e:
        logger.error(str(e))
        logger.error(traceback.format_exc())
        crash_rpt()


def process_data():
    # Group by birth month within the example reporting year.
    try:
        global all_dfs

        # Set up preliminary vars
        aggregate_data = data
        meta_data = load_meta_data()
        survival_meta_data = load_time_to_event_meta_data()
        file_path_text.set("Processing...")
        window.update_idletasks()

        # Make sure all empty white space is changed to NoneType and also capitalizes all strings
        aggregate_data = replace_var_names(aggregate_data, meta_data)
        aggregate_data = aggregate_data.map(
            lambda x: x.upper().strip() if type(x) == str else x
        )  # This may need to be removed since it isn't a very sophisticated way of ensuring this
        aggregate_data = aggregate_data.map(lambda x: None if x == "" else x)

        # Derive new variables
        aggregate_data["Birth month"] = aggregate_data["Date of birth"].map(lambda x: x.month)

        aggregate_data["Age"] = aggregate_data["Date of birth"].apply(age)

        # aggregate_data["Current"] = aggregate_data.apply(current, axis=1, query_date=intervention_start_date)

        aggregate_data["Age group"] = pd.cut(
            aggregate_data["Age"],
            bins=[0, 44, 49, 64, 75, float("Inf")],
            labels=["<45", "45-49", "50-64", "65-75", ">75"],
        )

        aggregate_data["Eligible"] = "Eligible"
        aggregate_data["Eligible"] = np.where(
            aggregate_data["Age"] < minimum_age, "Not Eligible", aggregate_data["Eligible"]
        )
        aggregate_data["Eligible"] = np.where(
            aggregate_data["Age"] > maximum_age, "Not Eligible", aggregate_data["Eligible"]
        )
        # aggregate_data["Eligible"] = np.where(aggregate_data["Age"]==None,"Not Eligible",aggregate_data["Eligible"])

        # TODO: create a loop to make derived and subset tables and/or add to metadata
        # subset_vars_dict = {
        #     "FIT test results":{
        #         "Is subset":True,
        #         "Subset parameters":{
        #             "Primary date variable":"Date of FIT test results",
        #             "Subset variables":{
        #                 "Referred for Colonoscopy after positive FIT test":"Date referred for colonoscopy",
        #                 "Completed Colonoscopy after positive FIT test":"Date completed colonoscopy",
        #                 "Colonoscopy results among those with positive FIT tests"
        #             },
        #         }
        #     }
        # }

        ### Create variables for tracking positive fit tests
        pos_fits = aggregate_data["FIT test results"] == "POS"

        valid_colo_referred = (
            aggregate_data["Date referred for colonoscopy"]
            >= aggregate_data["Date of FIT test results"]
        )
        aggregate_data["Referred for colonoscopy after positive FIT test"] = np.where(
            pos_fits, "N", None
        )
        aggregate_data["Referred for colonoscopy after positive FIT test"] = np.where(
            (pos_fits) & (valid_colo_referred),
            "Y",
            aggregate_data["Referred for colonoscopy after positive FIT test"],
        )
        # aggregate_data["Referred for Colonoscopy after positive FIT test"] = np.where((pos_fits) & (valid_referred), aggregate_data["Referred for colonoscopy"], None)

        valid_completed = (
            aggregate_data["Date completed colonoscopy"] >= aggregate_data["Date of FIT test results"]
        )
        aggregate_data["Completed colonoscopy after positive FIT test"] = np.where(pos_fits, "N", None)
        aggregate_data["Completed colonoscopy after positive FIT test"] = np.where(
            (pos_fits) & (valid_completed),
            "Y",
            aggregate_data["Completed colonoscopy after positive FIT test"],
        )
        aggregate_data["Colonoscopy result after positive FIT test"] = np.where(
            (pos_fits) & (valid_completed), aggregate_data["Colonoscopy result"], None
        )

        # aggregate_data["Reason colonoscopy not completed after positive FIT test"] = np.where(pos_fits,aggregate_data["Reason colonoscopy not completed"],None)

        valid_treat_referred = (
            aggregate_data["Date referred to treatment"] >= aggregate_data["Date of FIT test results"]
        )
        aggregate_data["Referred to treatment after positive FIT test"] = np.where(pos_fits, "N", None)
        aggregate_data["Referred to treatment after positive FIT test"] = np.where(
            (pos_fits) & (valid_treat_referred),
            "Y",
            aggregate_data["Referred to treatment after positive FIT test"],
        )

        aggregate_data["Treatment outcome after positive FIT test"] = np.where(
            pos_fits, aggregate_data["Treatment outcome"], None
        )

        ### Create variables for tracking mailed fit tests
        mailed_fits = aggregate_data["FK Status"] == "MAILED"

        kit_returned = aggregate_data["Was completed FIT kit returned"] == "Y"
        aggregate_data["Was completed FIT kit returned among mailed FIT kit recipients"] = np.where(
            (mailed_fits) & (kit_returned), "Y", None
        )
        aggregate_data["FIT test results among mailed FIT kit recipients"] = np.where(
            mailed_fits, aggregate_data["FIT test results"], None
        )

        colo_referred = aggregate_data["Referred for colonoscopy"] == "Y"
        aggregate_data["Referred for colonoscopy among mailed FIT kit recipients"] = np.where(
            (mailed_fits) & (colo_referred), "Y", None
        )
        aggregate_data[
            "Referred for colonoscopy after positive FIT test among mailed FIT kit recipients"
        ] = np.where((mailed_fits) & (colo_referred) & (pos_fits), "Y", None)

        colo_completed = aggregate_data["Was colonoscopy completed"] == "Y"
        aggregate_data["Completed colonoscopy among mailed FIT kit recipients"] = np.where(
            (mailed_fits) & (colo_completed), "Y", None
        )
        aggregate_data[
            "Completed colonoscopy after positive FIT test among mailed FIT kit recipients"
        ] = np.where((mailed_fits) & (colo_completed) & (pos_fits), "Y", None)
        aggregate_data["Colonoscopy result among mailed FIT kit recipients"] = np.where(
            mailed_fits, aggregate_data["Colonoscopy result"], None
        )
        aggregate_data["Colonoscopy result after positive FIT test among mailed FIT kit recipients"] = (
            np.where((mailed_fits) & (pos_fits), aggregate_data["Colonoscopy result"], None)
        )

        treat_referred = aggregate_data["Referred to treatment"] == "Y"
        aggregate_data["Referred to treatment among mailed FIT kit recipients"] = np.where(
            (mailed_fits) & (treat_referred), "Y", None
        )
        aggregate_data[
            "Referred to treatment after positive FIT test among mailed FIT kit recipients"
        ] = np.where((mailed_fits) & (treat_referred) & (pos_fits), "Y", None)

        aggregate_data["Treatment outcome among mailed FIT kit recipients"] = np.where(
            mailed_fits, aggregate_data["Treatment outcome"], None
        )
        aggregate_data["Treatment outcome after positive FIT test among mailed FIT kit recipients"] = (
            np.where((mailed_fits) & (pos_fits), aggregate_data["Treatment outcome"], None)
        )

        ### Start of loop
        loop_dict = build_loop_dict()
        iteration = 0
        aggregation_progress["maximum"] = len(loop_dict)
        for key, value in loop_dict.items():
            loop_dfs = None
            loop_data = aggregate_data.loc[aggregate_data["Eligible"] == "Eligible"]
            relevant_patients = check_months(
                loop_data["Birth month"], value["Start date"], value["End date"]
            )
            loop_data = loop_data.loc[relevant_patients].copy()

            survival_df, dates_df = time_to_event(loop_data, survival_meta_data)
            loop_data = mark_missing(loop_data, meta_data)
            loop_dfs = aggregate_groups(loop_data, meta_data)
            loop_dfs.append(survival_df)

            loop_dict[key]["Dataframes"] = loop_dfs
            iteration += 1
            # aggregation_progress.set(iteration)
            aggregation_progress.step(1)
            window.update_idletasks()
        all_dfs = loop_dict

        ### Finish up processing, stop progress bar, enable save button
        aggregation_progress.stop()
        save_file_btn["state"] = NORMAL
        aggregation_progress.stop()
        file_path_text.set("Ready to save")
    except Exception as e:
        logger.error(str(e))
        logger.error(traceback.format_exc())
        crash_rpt()


def build_loop_dict():
    # This should output a dict with the keys being the date range (which will be the
    # sheet name for the save function) and include values for the stop date and
    # dataframe to be saved to a sheet
    loop_dict = {}

    today = intervention_start_date + rd.relativedelta(years=1)
    delta = rd.relativedelta(today, intervention_start_date)
    num_months = delta.months + (delta.years * 12)
    step_list = [
        [3, "Quarter"],
        [1, ""],
    ]  # ,[6,"Half-year"],[12,"Year"]] #TODO: Consider adding overall as an option with a month-step equal to num_months

    loop_dict["Overall"] = {
        "Start date": intervention_start_date,
        "End date": (intervention_start_date + rd.relativedelta(months=num_months))
        - timedelta(
            days=1
        ),  # this portion commented because we will be excluding the first day of the following month in the processing code
        "Dataframes": None,
    }
    for month_step, step_str in step_list:
        for months_elapsed in range(0, num_months + 1, month_step):
            if (
                months_elapsed > 0
            ):  # this if-statment excludes the intervention start date from the list of end dates
                start_date = intervention_start_date + rd.relativedelta(
                    months=months_elapsed - month_step
                )
                end_date = (
                    (intervention_start_date + rd.relativedelta(months=months_elapsed))
                    - timedelta(days=1)
                )  # this portion commented because we will be excluding the first day of the following month in the processing code
                if month_step == 1:
                    new_key = start_date.strftime("%b")
                elif month_step > 1:
                    new_key = (
                        step_str + ", " + start_date.strftime("%b") + " - " + end_date.strftime("%b")
                    )
                loop_dict[new_key] = {
                    "Start date": start_date,
                    "End date": end_date,
                    "Dataframes": None,
                }

    return loop_dict


def write_workbook(savepath, reports):
    """Export only the summary tables to a fresh Excel workbook."""
    with pd.ExcelWriter(savepath, engine="openpyxl") as writer:
        for sheet_name, parameters in reports.items():
            ws = writer.book.create_sheet(sheet_name)
            row = 0
            for df in parameters["Dataframes"]:
                if df.empty:
                    continue
                ws.cell(row + 1, 1, df.title)
                df.to_excel(writer, sheet_name=sheet_name, startrow=row + 1)
                row += len(df.index) + 3


def save_file():
    savepath = fd.asksaveasfilename(
        filetypes=[("Excel workbook", "*.xlsx")], defaultextension=".xlsx", initialdir=working_dir
    )
    if not savepath:
        return
    if os.path.realpath(savepath) == os.path.realpath(filepath):
        messagebox.showerror("Error", "Select a different file for the report.")
        return
    try:
        file_path_text.set("Saving...")
        window.update_idletasks()
        write_workbook(savepath, all_dfs)
        file_path_text.set("Saving complete")
    except Exception:
        crash_rpt("Unable to save the report")


####### Set global vars ####################################################
filepath = None
data = None
working_dir = None
all_dfs = None
minimum_age = 45
maximum_age = 75
# Fixed example period replaces site-specific dates.
intervention_start_date = pd.Timestamp(2022, 1, 1)
current_dir = os.getcwd()
query_date = intervention_start_date
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

if __name__ == "__main__":
    from tkinter import (
        Button,
        DISABLED,
        DoubleVar,
        HORIZONTAL,
        Label,
        NORMAL,
        StringVar,
        Tk,
        filedialog as fd,
        messagebox,
        ttk,
    )

    window = Tk()

    window.title("DAGA | Synthetic data only")

    tab_control = ttk.Notebook(window)
    aggregation_tab = ttk.Frame(tab_control)
    tab_control.add(aggregation_tab, text="Aggregation")
    tab_control.pack(expand=1, fill="both")

    # fill aggregation tab
    load_file_label = Label(aggregation_tab, text="Step 1:", justify="right")
    load_file_label.grid(row=0, column=0)

    load_file_btn = Button(
        aggregation_tab, text="Select Source Data", command=load_file, width=20, justify="center"
    )
    load_file_btn.grid(row=0, column=1)

    file_path_text = StringVar()
    current_file_name = Label(
        aggregation_tab, textvariable=file_path_text, wraplength=150, justify="center"
    )
    current_file_name.grid(row=1, column=1)
    file_path_text.set("Current File: No file selected")

    process_data_label = Label(aggregation_tab, text="Step 2:", justify="right")
    process_data_label.grid(row=2, column=0)

    process_data_btn = Button(
        aggregation_tab,
        text="Process Data",
        command=process_data,
        state=DISABLED,
        width=20,
        justify="center",
    )
    process_data_btn.grid(row=2, column=1)

    aggregation_progress_var = DoubleVar()
    aggregation_progress = ttk.Progressbar(
        aggregation_tab,
        orient=HORIZONTAL,
        length=150,
        mode="determinate",
        variable=aggregation_progress_var,
    )
    aggregation_progress.grid(row=3, column=1, padx=10, pady=5)

    save_file_label = Label(aggregation_tab, text="Step 3:", justify="right")
    save_file_label.grid(row=4, column=0)

    save_file_btn = Button(
        aggregation_tab,
        text="Save Aggregated Data",
        command=save_file,
        state=DISABLED,
        width=20,
        justify="center",
    )
    save_file_btn.grid(row=4, column=1)

    window.resizable(False, False)
    app = window.mainloop()
