"""Предобработка портфеля Bondora для одной задачи: дефолт по полям заявки.

Статистики внутри фолда. Поля после выдачи и скоринг самой площадки в модель не входят.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SOURCE_URL = "https://www.bondora.com/marketing/media/LoanData.zip"
KAGGLE_URL = "https://www.kaggle.com/datasets/sid321axn/bondora-peer-to-peer-lending-loan-data"
RANDOM_STATE = 42
SAMPLE_SIZE = 40_000

# Поля после выдачи, идентификаторы и собственный скоринг Bondora.
# Их нет во входах моделей: по ним ответ уже виден или это чужая модель.
LEAKAGE_COLUMNS = [
    "ReportAsOfEOD",
    "LoanId",
    "LoanNumber",
    "ListedOnUTC",
    "BiddingStartedOn",
    "BidsPortfolioManager",
    "BidsApi",
    "BidsManual",
    "PartyId",
    "LoanApplicationStartedDate",
    "ContractEndDate",
    "FirstPaymentDate",
    "MaturityDate_Original",
    "MaturityDate_Last",
    "DateOfBirth",
    "County",
    "City",
    "EmploymentPosition",
    "ActiveScheduleFirstPaymentReached",
    "PlannedPrincipalTillDate",
    "PlannedInterestTillDate",
    "LastPaymentOn",
    "CurrentDebtDaysPrimary",
    "DebtOccuredOn",
    "CurrentDebtDaysSecondary",
    "DebtOccuredOnForSecondary",
    "ExpectedLoss",
    "LossGivenDefault",
    "ExpectedReturn",
    "ProbabilityOfDefault",
    "DefaultDate",
    "PrincipalOverdueBySchedule",
    "PlannedPrincipalPostDefault",
    "PlannedInterestPostDefault",
    "EAD1",
    "EAD2",
    "PrincipalRecovery",
    "InterestRecovery",
    "RecoveryStage",
    "StageActiveSince",
    "ModelVersion",
    "Rating",
    "EL_V0",
    "Rating_V0",
    "EL_V1",
    "Rating_V1",
    "Rating_V2",
    "Status",
    "Restructured",
    "ActiveLateCategory",
    "WorseLateCategory",
    "PrincipalPaymentsMade",
    "InterestAndPenaltyPaymentsMade",
    "PrincipalWriteOffs",
    "InterestAndPenaltyWriteOffs",
    "PrincipalBalance",
    "InterestAndPenaltyBalance",
    "GracePeriodStart",
    "GracePeriodEnd",
    "NextPaymentDate",
    "NextPaymentNr",
    "NrOfScheduledPayments",
    "ReScheduledOn",
    "PrincipalDebtServicingCost",
    "InterestAndPenaltyDebtServicingCost",
    "ActiveLateLastPaymentCategory",
    "CreditScoreEsEquifaxRisk",
]

LOAD_COLUMNS = [
    "ReportAsOfEOD",
    "LoanId",
    "LoanDate",
    "DefaultDate",
    "Age",
    "Gender",
    "Country",
    "AppliedAmount",
    "Amount",
    "Interest",
    "LoanDuration",
    "MonthlyPayment",
    "UseOfLoan",
    "Education",
    "MaritalStatus",
    "EmploymentStatus",
    "EmploymentDurationCurrentEmployer",
    "OccupationArea",
    "HomeOwnershipType",
    "VerificationType",
    "LanguageCode",
    "NewCreditCustomer",
    "ApplicationSignedHour",
    "ApplicationSignedWeekday",
    "MonthlyPaymentDay",
    "IncomeFromPrincipalEmployer",
    "IncomeFromPension",
    "IncomeFromFamilyAllowance",
    "IncomeFromSocialWelfare",
    "IncomeFromLeavePay",
    "IncomeFromChildSupport",
    "IncomeOther",
    "IncomeTotal",
    "ExistingLiabilities",
    "LiabilitiesTotal",
    "RefinanceLiabilities",
    "DebtToIncome",
    "FreeCash",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
    "CreditScoreEsMicroL",
    "CreditScoreEeMini",
    "CreditScoreFiAsiakasTietoRiskGrade",
]

INCOME_COLUMNS = [
    "IncomeFromPrincipalEmployer",
    "IncomeFromPension",
    "IncomeFromFamilyAllowance",
    "IncomeFromSocialWelfare",
    "IncomeFromLeavePay",
    "IncomeFromChildSupport",
    "IncomeOther",
    "IncomeTotal",
]

SHARED_NUMERIC = [
    "Age",
    "Interest",
    "LoanDuration",
    *INCOME_COLUMNS,
    "ExistingLiabilities",
    "LiabilitiesTotal",
    "RefinanceLiabilities",
    "DebtToIncome",
    "FreeCash",
    "NoOfPreviousLoansBeforeLoan",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "PreviousEarlyRepaymentsCountBeforeLoan",
    "ApplicationSignedHour",
    "ApplicationSignedWeekday",
    "MonthlyPaymentDay",
]

SHARED_CATEGORICAL = [
    "Gender",
    "Country",
    "Education",
    "MaritalStatus",
    "EmploymentStatus",
    "EmploymentDurationCurrentEmployer",
    "OccupationArea",
    "HomeOwnershipType",
    "VerificationType",
    "LanguageCode",
    "NewCreditCustomer",
    "UseOfLoan",
    "CreditScoreEsMicroL",
    "CreditScoreEeMini",
    "CreditScoreFiAsiakasTietoRiskGrade",
]

MONEY_COLUMNS = [
    *INCOME_COLUMNS,
    "AppliedAmount",
    "Amount",
    "LiabilitiesTotal",
    "FreeCash",
    "AmountOfPreviousLoansBeforeLoan",
    "PreviousRepaymentsBeforeLoan",
    "MonthlyPayment",
    "DebtToIncome",
]

FEATURE_RU = {
    "Age": "возраст",
    "Interest": "ставка, которую готов платить",
    "LoanDuration": "срок, мес.",
    "IncomeFromPrincipalEmployer": "доход с работы",
    "IncomeFromPension": "пенсия",
    "IncomeFromFamilyAllowance": "семейное пособие",
    "IncomeFromSocialWelfare": "соцвыплаты",
    "IncomeFromLeavePay": "декретные",
    "IncomeFromChildSupport": "алименты",
    "IncomeOther": "прочий доход",
    "IncomeTotal": "доход всего",
    "ExistingLiabilities": "число действующих обязательств",
    "LiabilitiesTotal": "сумма обязательств",
    "RefinanceLiabilities": "сколько обязательств рефинансирует",
    "DebtToIncome": "долг к доходу",
    "FreeCash": "свободные деньги в месяц",
    "NoOfPreviousLoansBeforeLoan": "число прошлых займов на площадке",
    "AmountOfPreviousLoansBeforeLoan": "сумма прошлых займов",
    "PreviousRepaymentsBeforeLoan": "погашения до этого займа",
    "PreviousEarlyRepaymentsCountBeforeLoan": "число досрочных погашений",
    "ApplicationSignedHour": "час подписи заявки",
    "ApplicationSignedWeekday": "день недели подписи",
    "MonthlyPaymentDay": "день платежа",
    "AppliedAmount": "запрошенная сумма",
    "Amount": "выданная сумма",
    "MonthlyPayment": "ежемесячный платёж",
    "Gender": "пол",
    "Country": "страна",
    "Education": "образование",
    "MaritalStatus": "семейное положение",
    "EmploymentStatus": "занятость",
    "EmploymentDurationCurrentEmployer": "стаж у текущего работодателя",
    "OccupationArea": "отрасль",
    "HomeOwnershipType": "жильё",
    "VerificationType": "проверка дохода",
    "LanguageCode": "язык анкеты",
    "NewCreditCustomer": "новый клиент площадки",
    "UseOfLoan": "цель займа",
    "CreditScoreEsMicroL": "балл Equifax MicroL",
    "CreditScoreEeMini": "балл эстонского бюро",
    "CreditScoreFiAsiakasTietoRiskGrade": "балл финского бюро",
    "IncomeTotal_band": "доход, квартиль",
    "AppliedAmount_band": "запрос, квартиль",
    "default": "дефолт",
}


def columns_for(task: str) -> list[str]:
    """Входы модели. Суммы, которых на заявке ещё нет, в список не попадают."""
    numeric = list(SHARED_NUMERIC)
    if task == "default":
        numeric += ["AppliedAmount", "Amount", "MonthlyPayment"]
    elif task == "amount":
        numeric += ["AppliedAmount"]
    elif task == "demand":
        pass
    else:
        raise ValueError(task)
    return numeric + list(SHARED_CATEGORICAL)


def bin_columns_for(task: str) -> list[str]:
    cols = ["IncomeTotal"]
    if task in {"default", "amount"}:
        cols.append("AppliedAmount")
    return cols


def assert_no_leakage() -> None:
    for task in ("default", "amount", "demand"):
        cols = columns_for(task)
        if len(cols) < 20:
            raise AssertionError(f"{task}: признаков {len(cols)}, нужно не меньше 20")
        leaked = set(cols) & set(LEAKAGE_COLUMNS)
        if leaked:
            raise AssertionError(f"{task}: утечка {sorted(leaked)}")
        if "default" in cols or "DefaultDate" in cols:
            raise AssertionError(task)
        if task != "default" and "MonthlyPayment" in cols:
            raise AssertionError(task)
        if task == "amount" and "Amount" in cols:
            raise AssertionError(task)
        if task == "demand" and {"Amount", "AppliedAmount"} & set(cols):
            raise AssertionError(task)


def load_loans(path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=LOAD_COLUMNS, low_memory=False)
    frame["LoanDate"] = pd.to_datetime(frame["LoanDate"], errors="coerce")
    frame["ReportAsOfEOD"] = pd.to_datetime(frame["ReportAsOfEOD"], errors="coerce")
    frame["DefaultDate"] = pd.to_datetime(frame["DefaultDate"], errors="coerce")
    return frame


def file_column_count(path) -> int:
    return len(pd.read_csv(path, nrows=0).columns)


def split_by_maturity(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Займы моложе 12 месяцев не размечаются: дефолт мог ещё не наступить."""
    report_date = frame["ReportAsOfEOD"].dropna().iloc[0]
    cutoff = report_date - pd.DateOffset(months=12)
    known_date = frame["LoanDate"].notna()
    eligible = frame.loc[known_date & (frame["LoanDate"] <= cutoff)].copy()
    info = {
        "rows_file": int(len(frame)),
        "rows_young": int((known_date & (frame["LoanDate"] > cutoff)).sum()),
        "rows_bad_date": int((~known_date).sum()),
        "rows_eligible": int(len(eligible)),
        "report_date": str(pd.Timestamp(report_date).date()),
        "cutoff": str(pd.Timestamp(cutoff).date()),
        "duplicate_loan_id": int(frame["LoanId"].duplicated().sum()),
    }
    eligible = eligible.drop_duplicates(subset=["LoanId"]).reset_index(drop=True)
    eligible["default"] = eligible["DefaultDate"].notna().astype(int)
    info["default_rate_eligible"] = float(eligible["default"].mean())
    return eligible, info


def _map_codes(series: pd.Series, labels: dict[int, str], unknown: set[int]) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    codes = numeric.round()

    def one(value: float) -> str:
        if pd.isna(value):
            return "не указано"
        code = int(value)
        if code in unknown:
            return "не указано"
        return labels.get(code, f"код {code}")

    return codes.map(one)


def fix_errors(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Исправляет коды вне справочника. Пороги здесь из описания полей, не из квантилей выборки."""
    data = frame.copy()
    report: dict[str, int] = {}

    age = pd.to_numeric(data["Age"], errors="coerce")
    bad_age = age.notna() & ((age < 18) | (age > 80))
    report["age_out_of_range"] = int(bad_age.sum())
    data["Age"] = age.mask(bad_age)

    day = pd.to_numeric(data["MonthlyPaymentDay"], errors="coerce")
    bad_day = day.notna() & ~day.between(1, 31)
    report["payment_day_out_of_range"] = int(bad_day.sum())
    data["MonthlyPaymentDay"] = day.mask(bad_day)

    data["Education"] = _map_codes(
        data["Education"],
        {1: "начальное", 2: "основное", 3: "профессиональное", 4: "среднее", 5: "высшее"},
        {-1, 0},
    )
    data["Gender"] = _map_codes(
        data["Gender"],
        {0: "мужской", 1: "женский", 2: "не указан"},
        set(),
    )
    data["MaritalStatus"] = _map_codes(
        data["MaritalStatus"],
        {1: "женат или замужем", 2: "сожительство", 3: "не в браке", 4: "развод", 5: "вдовец или вдова"},
        {-1, 0},
    )
    data["EmploymentStatus"] = _map_codes(
        data["EmploymentStatus"],
        {
            1: "без работы",
            2: "частичная занятость",
            3: "полная занятость",
            4: "самозанятый",
            5: "предприниматель",
            6: "пенсионер",
        },
        {-1, 0},
    )
    data["HomeOwnershipType"] = _map_codes(
        data["HomeOwnershipType"],
        {
            0: "без жилья",
            1: "собственник",
            2: "живёт с родителями",
            3: "аренда с мебелью",
            4: "аренда без мебели",
            5: "муниципальное",
            6: "совместная аренда",
            7: "совместная собственность",
            8: "ипотека",
            9: "собственность с обременением",
            10: "другое",
        },
        {-1},
    )
    data["VerificationType"] = _map_codes(
        data["VerificationType"],
        {
            0: "не задано",
            1: "доход не проверен",
            2: "доход не проверен, звонок",
            3: "доход проверен",
            4: "доход и расходы проверены",
        },
        {-1},
    )
    data["OccupationArea"] = _map_codes(
        data["OccupationArea"],
        {
            1: "другое",
            2: "добыча",
            3: "обработка",
            4: "энергетика",
            5: "коммунальные услуги",
            6: "строительство",
            7: "торговля",
            8: "транспорт и склады",
            9: "гостиницы и общепит",
            10: "связь и IT",
            11: "финансы и страхование",
            12: "недвижимость",
            13: "исследования",
            14: "администрирование",
            15: "госслужба",
            16: "образование",
            17: "здравоохранение",
            18: "искусство",
            19: "сельское хозяйство",
        },
        {-1, 0},
    )
    data["UseOfLoan"] = _map_codes(
        data["UseOfLoan"],
        {
            0: "рефинансирование",
            1: "недвижимость",
            2: "ремонт",
            3: "бизнес",
            4: "образование",
            5: "путешествие",
            6: "транспорт",
            7: "другое",
            8: "здоровье",
        },
        {-1},
    )
    tenure = {
        "MoreThan5Years": "больше 5 лет",
        "UpTo5Years": "до 5 лет",
        "UpTo4Years": "до 4 лет",
        "UpTo3Years": "до 3 лет",
        "UpTo2Years": "до 2 лет",
        "UpTo1Year": "до 1 года",
        "Retiree": "пенсионер",
        "Other": "другое",
        "TrialPeriod": "испытательный срок",
    }
    duration = data["EmploymentDurationCurrentEmployer"].astype("string")
    data["EmploymentDurationCurrentEmployer"] = duration.map(tenure).fillna("не указано")

    micro = data["CreditScoreEsMicroL"].astype("string").str.strip()
    micro = micro.mask(micro.isna() | micro.isin(["", "M", "<NA>", "nan"]), "не указано")
    data["CreditScoreEsMicroL"] = micro.astype(str)

    ee = pd.to_numeric(data["CreditScoreEeMini"], errors="coerce")
    ee_label = ee.round().astype("Int64").astype(str)
    ee_label = ee_label.where(ee.notna() & (ee != 0), "не указано")
    data["CreditScoreEeMini"] = ee_label.replace({"<NA>": "не указано"})

    fi = data["CreditScoreFiAsiakasTietoRiskGrade"].astype("string").str.strip()
    fi = fi.mask(fi.isna() | fi.isin(["", "<NA>", "nan"]), "не указано")
    data["CreditScoreFiAsiakasTietoRiskGrade"] = fi.astype(str)

    language = pd.to_numeric(data["LanguageCode"], errors="coerce").round().astype("Int64").astype(str)
    data["LanguageCode"] = language.where(pd.to_numeric(data["LanguageCode"], errors="coerce").notna(), "не указано")
    data["LanguageCode"] = data["LanguageCode"].replace({"<NA>": "не указано"})

    new_customer = data["NewCreditCustomer"].map({True: "новый", False: "повторный", "True": "новый", "False": "повторный"})
    data["NewCreditCustomer"] = new_customer.fillna("не указано")
    data["Country"] = data["Country"].astype("string").fillna("не указано").astype(str)

    for column in [*SHARED_NUMERIC, "Amount", "AppliedAmount"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    unknown_share = {}
    for column in SHARED_CATEGORICAL:
        unknown_share[column] = float((data[column].astype(str) == "не указано").mean())
    report["unknown_share"] = unknown_share
    return data, report


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Обрезает денежные поля по квантилям обучающего фолда."""

    def __init__(self, cols=None, lower=0.01, upper=0.99):
        self.cols = cols
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        frame = self._frame(X)
        self.bounds_ = {}
        for column in self._present(frame):
            values = pd.to_numeric(frame[column], errors="coerce")
            if values.notna().sum() < 20:
                continue
            lo = float(np.nanquantile(values.to_numpy(dtype=float), self.lower))
            hi = float(np.nanquantile(values.to_numpy(dtype=float), self.upper))
            if np.isfinite(lo) and np.isfinite(hi) and lo < hi:
                self.bounds_[column] = (lo, hi)
        return self

    def transform(self, X):
        frame = self._frame(X)
        for column, (lo, hi) in self.bounds_.items():
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce").clip(lo, hi)
        return frame

    def _present(self, frame: pd.DataFrame) -> list[str]:
        wanted = list(self.cols or [])
        return [column for column in wanted if column in frame.columns]

    @staticmethod
    def _frame(X) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("QuantileClipper ожидает таблицу pandas")
        return X.copy()


class QuantileBinner(BaseEstimator, TransformerMixin):
    """Квартили дохода и запроса. Границы считаются на обучающем фолде."""

    def __init__(self, cols=None, n_bins=4):
        self.cols = cols
        self.n_bins = n_bins

    def fit(self, X, y=None):
        frame = X if isinstance(X, pd.DataFrame) else None
        if frame is None:
            raise TypeError("QuantileBinner ожидает таблицу pandas")
        self.edges_ = {}
        for column in self.cols or []:
            if column not in frame.columns:
                continue
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(values).sum() < 20:
                continue
            edges = np.unique(np.nanquantile(values, np.linspace(0, 1, self.n_bins + 1)))
            if len(edges) >= 3:
                self.edges_[column] = edges
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("QuantileBinner ожидает таблицу pandas")
        frame = X.copy()
        for column, edges in self.edges_.items():
            if column not in frame.columns:
                continue
            bands = pd.cut(
                pd.to_numeric(frame[column], errors="coerce"),
                bins=edges,
                include_lowest=True,
                duplicates="drop",
            )
            frame[f"{column}_band"] = bands.astype(str).replace({"nan": "не указано"})
        return frame


class RareGrouper(BaseEstimator, TransformerMixin):
    """Редкие категории обучающего фолда собирает в «другое»."""

    def __init__(self, min_frac=0.01):
        self.min_frac = min_frac

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RareGrouper ожидает таблицу pandas")
        self.keep_ = {}
        for column in X.columns:
            if pd.api.types.is_numeric_dtype(X[column]):
                continue
            share = X[column].astype(str).value_counts(normalize=True)
            self.keep_[column] = set(share[share >= self.min_frac].index)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("RareGrouper ожидает таблицу pandas")
        frame = X.copy()
        for column, keep in self.keep_.items():
            if column not in frame.columns:
                continue
            values = frame[column].astype(str)
            frame[column] = np.where(values.isin(keep), values, "другое")
        return frame


class GaussianNoiseAugmenter(BaseEstimator):
    """Сдвигает денежные поля на шум. Только fit_resample, на проверке шага нет."""

    def __init__(self, cols=None, noise=0.02, random_state=42):
        self.cols = cols
        self.noise = noise
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def fit_resample(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("GaussianNoiseAugmenter ожидает таблицу pandas")
        frame = X.reset_index(drop=True).copy()
        target = np.asarray(y)
        columns = [column for column in (self.cols or []) if column in frame.columns]
        if not columns:
            return frame, target
        values = frame[columns].apply(pd.to_numeric, errors="coerce")
        std = values.std(ddof=0).to_numpy(dtype=float)
        rng = np.random.default_rng(self.random_state)
        noise = rng.normal(0.0, self.noise * std + 1e-9, size=values.shape)
        frame[columns] = values.to_numpy(dtype=float) + noise
        return frame, target


def make_model_pipeline(task: str, estimator) -> ImbPipeline:
    """Шум, квантили, бинны и one-hot учатся внутри фолда. Тест туда не входит.

    Ресэмплинг только у классификатора и только на строках, на которых модель учится.
    """
    prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                make_column_selector(dtype_include="number"),
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                make_column_selector(dtype_include=object),
            ),
        ],
        remainder="drop",
    )
    steps = [
        ("noise", GaussianNoiseAugmenter(cols=MONEY_COLUMNS, noise=0.02, random_state=RANDOM_STATE)),
        ("clip", QuantileClipper(cols=MONEY_COLUMNS)),
        ("bins", QuantileBinner(cols=bin_columns_for(task))),
        ("rare", RareGrouper(min_frac=0.005)),
        ("prep", prep),
    ]
    if task == "default":
        steps.append(("under", RandomUnderSampler(sampling_strategy=1.0, random_state=RANDOM_STATE)))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


assert_no_leakage()
