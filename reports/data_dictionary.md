# Data dictionary (application_train, after cleaning)

Rows: 307,511 | Columns: 107

| column | dtype | % missing | unique | description | note |
|---|---|---|---|---|---|
| SK_ID_CURR | int64 | 0.0 | 307511 | ID of loan in our sample | IDENTIFIER. Exclude from model inputs |
| TARGET | int8 | 0.0 | 2 | Target variable (1 - client with payment difficulties: he/she had late payment more than X days on at least one of the first Y installments of the loan in our sample, 0 - all other cases) | TARGET. 1 = payment difficulties, 0 = otherwise |
| NAME_CONTRACT_TYPE | category | 0.0 | 2 | Identification if loan is cash or revolving |  |
| CODE_GENDER | category | 0.0 | 2 | Gender of the client | SENSITIVE: check subgroup performance |
| FLAG_OWN_CAR | category | 0.0 | 2 | Flag if the client owns a car |  |
| FLAG_OWN_REALTY | category | 0.0 | 2 | Flag if client owns a house or flat |  |
| CNT_CHILDREN | int64 | 0.0 | 15 | Number of children the client has | SENSITIVE: check subgroup performance |
| AMT_INCOME_TOTAL | float32 | 0.0 | 2548 | Income of the client |  |
| AMT_CREDIT | float32 | 0.0 | 5603 | Credit amount of the loan |  |
| AMT_ANNUITY | float32 | 0.0 | 13672 | Loan annuity |  |
| AMT_GOODS_PRICE | float32 | 0.1 | 1002 | For consumer loans it is the price of the goods for which the loan is given |  |
| NAME_TYPE_SUITE | category | 0.4 | 7 | Who was accompanying client when he was applying for the loan |  |
| NAME_INCOME_TYPE | category | 0.0 | 8 | Clients income type (businessman, working, maternity leave,) |  |
| NAME_EDUCATION_TYPE | category | 0.0 | 5 | Level of highest education the client achieved |  |
| NAME_FAMILY_STATUS | category | 0.0 | 5 | Family status of the client | SENSITIVE: check subgroup performance |
| NAME_HOUSING_TYPE | category | 0.0 | 6 | What is the housing situation of the client (renting, living with parents, ...) |  |
| REGION_POPULATION_RELATIVE | float32 | 0.0 | 81 | Normalized population of region where client lives (higher number means the client lives in more populated region) |  |
| DAYS_BIRTH | int64 | 0.0 | 17460 | Client's age in days at the time of application | SENSITIVE: check subgroup performance |
| DAYS_EMPLOYED | float32 | 18.0 | 12573 | How many days before the application the person started current employment |  |
| DAYS_REGISTRATION | float32 | 0.0 | 15688 | How many days before the application did client change his registration |  |
| DAYS_ID_PUBLISH | int64 | 0.0 | 6168 | How many days before the application did client change the identity document with which he applied for the loan |  |
| OWN_CAR_AGE | float32 | 66.0 | 62 | Age of client's car |  |
| FLAG_MOBIL | int8 | 0.0 | 2 | Did client provide mobile phone (1=YES, 0=NO) |  |
| FLAG_EMP_PHONE | int8 | 0.0 | 2 | Did client provide work phone (1=YES, 0=NO) |  |
| FLAG_WORK_PHONE | int8 | 0.0 | 2 | Did client provide home phone (1=YES, 0=NO) |  |
| FLAG_CONT_MOBILE | int8 | 0.0 | 2 | Was mobile phone reachable (1=YES, 0=NO) |  |
| FLAG_PHONE | int8 | 0.0 | 2 | Did client provide home phone (1=YES, 0=NO) |  |
| FLAG_EMAIL | int8 | 0.0 | 2 | Did client provide email (1=YES, 0=NO) |  |
| OCCUPATION_TYPE | category | 31.3 | 18 | What kind of occupation does the client have |  |
| CNT_FAM_MEMBERS | float32 | 0.0 | 17 | How many family members does client have | SENSITIVE: check subgroup performance |
| REGION_RATING_CLIENT | int64 | 0.0 | 3 | Our rating of the region where client lives (1,2,3) |  |
| REGION_RATING_CLIENT_W_CITY | int64 | 0.0 | 3 | Our rating of the region where client lives with taking city into account (1,2,3) |  |
| WEEKDAY_APPR_PROCESS_START | category | 0.0 | 7 | On which day of the week did the client apply for the loan |  |
| HOUR_APPR_PROCESS_START | int64 | 0.0 | 24 | Approximately at what hour did the client apply for the loan |  |
| REG_REGION_NOT_LIVE_REGION | int64 | 0.0 | 2 | Flag if client's permanent address does not match contact address (1=different, 0=same, at region level) |  |
| REG_REGION_NOT_WORK_REGION | int64 | 0.0 | 2 | Flag if client's permanent address does not match work address (1=different, 0=same, at region level) |  |
| LIVE_REGION_NOT_WORK_REGION | int64 | 0.0 | 2 | Flag if client's contact address does not match work address (1=different, 0=same, at region level) |  |
| REG_CITY_NOT_LIVE_CITY | int64 | 0.0 | 2 | Flag if client's permanent address does not match contact address (1=different, 0=same, at city level) |  |
| REG_CITY_NOT_WORK_CITY | int64 | 0.0 | 2 | Flag if client's permanent address does not match work address (1=different, 0=same, at city level) |  |
| LIVE_CITY_NOT_WORK_CITY | int64 | 0.0 | 2 | Flag if client's contact address does not match work address (1=different, 0=same, at city level) |  |
| ORGANIZATION_TYPE | category | 18.0 | 57 | Type of organization where client works |  |
| EXT_SOURCE_1 | float32 | 56.4 | 114584 | Normalized score from external data source |  |
| EXT_SOURCE_2 | float32 | 0.2 | 119831 | Normalized score from external data source |  |
| EXT_SOURCE_3 | float32 | 19.8 | 814 | Normalized score from external data source |  |
| APARTMENTS_AVG | float32 | 50.7 | 2339 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| BASEMENTAREA_AVG | float32 | 58.5 | 3780 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| YEARS_BEGINEXPLUATATION_AVG | float32 | 48.8 | 285 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| ELEVATORS_AVG | float32 | 53.3 | 257 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| ENTRANCES_AVG | float32 | 50.3 | 285 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| FLOORSMAX_AVG | float32 | 49.8 | 403 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| LANDAREA_AVG | float32 | 59.4 | 3527 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| LIVINGAREA_AVG | float32 | 50.2 | 5199 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| NONLIVINGAREA_AVG | float32 | 55.2 | 3290 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| APARTMENTS_MODE | float32 | 50.7 | 760 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| BASEMENTAREA_MODE | float32 | 58.5 | 3841 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| YEARS_BEGINEXPLUATATION_MODE | float32 | 48.8 | 221 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| ELEVATORS_MODE | float32 | 53.3 | 26 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| ENTRANCES_MODE | float32 | 50.3 | 30 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| FLOORSMAX_MODE | float32 | 49.8 | 25 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| LANDAREA_MODE | float32 | 59.4 | 3563 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| LIVINGAREA_MODE | float32 | 50.2 | 5301 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| NONLIVINGAREA_MODE | float32 | 55.2 | 3327 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| APARTMENTS_MEDI | float32 | 50.7 | 1148 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| BASEMENTAREA_MEDI | float32 | 58.5 | 3772 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| YEARS_BEGINEXPLUATATION_MEDI | float32 | 48.8 | 245 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| ELEVATORS_MEDI | float32 | 53.3 | 46 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| ENTRANCES_MEDI | float32 | 50.3 | 46 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| FLOORSMAX_MEDI | float32 | 49.8 | 49 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| LANDAREA_MEDI | float32 | 59.4 | 3560 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| LIVINGAREA_MEDI | float32 | 50.2 | 5281 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| NONLIVINGAREA_MEDI | float32 | 55.2 | 3323 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| HOUSETYPE_MODE | category | 50.2 | 3 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| TOTALAREA_MODE | float32 | 48.3 | 5116 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| WALLSMATERIAL_MODE | category | 50.8 | 7 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| EMERGENCYSTATE_MODE | category | 47.4 | 2 | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |  |
| OBS_30_CNT_SOCIAL_CIRCLE | float32 | 0.3 | 33 | How many observation of client's social surroundings with observable 30 DPD (days past due) default |  |
| DEF_30_CNT_SOCIAL_CIRCLE | float32 | 0.3 | 10 | How many observation of client's social surroundings defaulted on 30 DPD (days past due)  |  |
| OBS_60_CNT_SOCIAL_CIRCLE | float32 | 0.3 | 33 | How many observation of client's social surroundings with observable 60 DPD (days past due) default |  |
| DEF_60_CNT_SOCIAL_CIRCLE | float32 | 0.3 | 9 | How many observation of client's social surroundings defaulted on 60 (days past due) DPD |  |
| DAYS_LAST_PHONE_CHANGE | float32 | 0.0 | 3773 | How many days before application did client change phone |  |
| FLAG_DOCUMENT_2 | int8 | 0.0 | 2 | Did client provide document 2 |  |
| FLAG_DOCUMENT_3 | int8 | 0.0 | 2 | Did client provide document 3 |  |
| FLAG_DOCUMENT_4 | int8 | 0.0 | 2 | Did client provide document 4 |  |
| FLAG_DOCUMENT_5 | int8 | 0.0 | 2 | Did client provide document 5 |  |
| FLAG_DOCUMENT_6 | int8 | 0.0 | 2 | Did client provide document 6 |  |
| FLAG_DOCUMENT_7 | int8 | 0.0 | 2 | Did client provide document 7 |  |
| FLAG_DOCUMENT_8 | int8 | 0.0 | 2 | Did client provide document 8 |  |
| FLAG_DOCUMENT_9 | int8 | 0.0 | 2 | Did client provide document 9 |  |
| FLAG_DOCUMENT_10 | int8 | 0.0 | 2 | Did client provide document 10 |  |
| FLAG_DOCUMENT_11 | int8 | 0.0 | 2 | Did client provide document 11 |  |
| FLAG_DOCUMENT_12 | int8 | 0.0 | 2 | Did client provide document 12 |  |
| FLAG_DOCUMENT_13 | int8 | 0.0 | 2 | Did client provide document 13 |  |
| FLAG_DOCUMENT_14 | int8 | 0.0 | 2 | Did client provide document 14 |  |
| FLAG_DOCUMENT_15 | int8 | 0.0 | 2 | Did client provide document 15 |  |
| FLAG_DOCUMENT_16 | int8 | 0.0 | 2 | Did client provide document 16 |  |
| FLAG_DOCUMENT_17 | int8 | 0.0 | 2 | Did client provide document 17 |  |
| FLAG_DOCUMENT_18 | int8 | 0.0 | 2 | Did client provide document 18 |  |
| FLAG_DOCUMENT_19 | int8 | 0.0 | 2 | Did client provide document 19 |  |
| FLAG_DOCUMENT_20 | int8 | 0.0 | 2 | Did client provide document 20 |  |
| FLAG_DOCUMENT_21 | int8 | 0.0 | 2 | Did client provide document 21 |  |
| AMT_REQ_CREDIT_BUREAU_HOUR | float32 | 13.5 | 5 | Number of enquiries to Credit Bureau about the client one hour before application |  |
| AMT_REQ_CREDIT_BUREAU_DAY | float32 | 13.5 | 9 | Number of enquiries to Credit Bureau about the client one day before application (excluding one hour before application) |  |
| AMT_REQ_CREDIT_BUREAU_WEEK | float32 | 13.5 | 9 | Number of enquiries to Credit Bureau about the client one week before application (excluding one day before application) |  |
| AMT_REQ_CREDIT_BUREAU_MON | float32 | 13.5 | 24 | Number of enquiries to Credit Bureau about the client one month before application (excluding one week before application) |  |
| AMT_REQ_CREDIT_BUREAU_QRT | float32 | 13.5 | 11 | Number of enquiries to Credit Bureau about the client 3 month before application (excluding one month before application) |  |
| AMT_REQ_CREDIT_BUREAU_YEAR | float32 | 13.5 | 25 | Number of enquiries to Credit Bureau about the client one day year (excluding last 3 months before application) |  |
| DAYS_EMPLOYED_ANOM | int8 | 0.0 | 2 |  | Created in cleaning: 1 if DAYS_EMPLOYED was the 365243 placeholder |