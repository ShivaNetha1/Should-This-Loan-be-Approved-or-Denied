-- SBA Loan Default Analysis — SQL Exploration Queries
-- Dataset: USA Small Business Administration (1987–2014)

create database sba;

use sba;

CREATE TABLE sba_loans (
    LoanNr_ChkDgt   varchar(100),
    Name            VARCHAR(100),
    City            VARCHAR(100),
    State           VARCHAR(100),
    Zip             VARCHAR(100),
    Bank            VARCHAR(100),
    BankState       VARCHAR(100),
    NAICS           varchar(200),
    ApprovalDate    VARCHAR(100),
    ApprovalFY      VARCHAR(100),
    Term            INT,
    NoEmp           INT,
    NewExist        VARCHAR(10),
    CreateJob       INT,
    RetainedJob     INT,
    FranchiseCode   VARCHAR(100),
    UrbanRural      VARCHAR(100),
    RevLineCr       VARCHAR(100),
    LowDoc          VARCHAR(100),
    ChgOffDate      VARCHAR(200),
    DisbursementDate VARCHAR(200),
    DisbursementGross VARCHAR(300),
    BalanceGross    VARCHAR(300),
    MIS_Status      VARCHAR(100),
    ChgOffPrinGr    VARCHAR(200),
    GrAppv          VARCHAR(300),
    SBA_Appv        VARCHAR(100) );

-- drop table sba_loans;
-- TRUNCATE TABLE sba_loans;  

SET sql_mode = '';

LOAD DATA INFILE 'C:/ProgramData/MySQL/MySQL Server 8.0/Uploads/loans.csv'
INTO TABLE sba_loans
FIELDS TERMINATED BY ','
ENCLOSED BY '"'
LINES TERMINATED BY '\r\n'
IGNORE 1 ROWS
(LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState, NAICS,
 ApprovalDate, ApprovalFY, Term, NoEmp, NewExist, CreateJob, RetainedJob,
 FranchiseCode, UrbanRural, RevLineCr, LowDoc, ChgOffDate, DisbursementDate,
 DisbursementGross, BalanceGross, MIS_Status, ChgOffPrinGr, GrAppv, SBA_Appv);

DESCRIBE sba_loans;
select count(*) from sba_loans;

select distinct(MIS_Status) from sba_loans;


-- Row count & column-wise null summary

SELECT COUNT(*) AS Total_Records,
SUM(CASE WHEN MIS_Status IS NULL THEN 1 ELSE 0 END) AS MIS_Status_Nulls,
SUM(CASE WHEN NAICS IS NULL OR NAICS = '0' THEN 1 ELSE 0 END) AS NAICS_Nulls,
SUM(CASE WHEN NewExist IS NULL THEN 1 ELSE 0 END)   AS NewExist_Nulls,
SUM(CASE WHEN ChgOffDate IS NULL THEN 1 ELSE 0 END) AS ChgOffDate_Nulls,
SUM(CASE WHEN LowDoc IS NULL THEN 1 ELSE 0 END) AS LowDoc_Nulls,
SUM(CASE WHEN RevLineCr IS NULL THEN 1 ELSE 0 END)   AS RevLineCr_Nulls
FROM sba_loans;


-- DEFAULT RATE OVERVIEW 
SELECT MIS_Status,
COUNT(*) AS Total_Loans,
ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER(), 2) AS Percentage
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY MIS_Status
ORDER BY Total_Loans DESC;


-- Default rate by state wise analysus
SELECT State,
COUNT(*)  AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)  AS Total_Defaults,
SUM(CASE WHEN MIS_Status = 'P I F' THEN 1 ELSE 0 END)  AS Total_PaidFull,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)   AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL AND State IS NOT NULL
GROUP BY State
ORDER BY Default_Rate_Pct DESC
LIMIT 15;


-- iNDUSTRY ANALYSIS — Default rate by NAICS sector
SELECT LEFT(NAICS, 2)  AS NAICS_Sector,
COUNT(*)     AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)  AS Total_Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2) AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL AND NAICS IS NOT NULL AND NAICS != '0' AND LENGTH(NAICS) >= 2
GROUP BY LEFT(NAICS, 2)
ORDER BY Default_Rate_Pct DESC;

-- YEAR-WISE TREND — Default rate by approval fiscal year

SELECT 
ApprovalFY AS Fiscal_Year,
COUNT(*)  AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)   AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL and ApprovalFY IS NOT NULL
GROUP BY ApprovalFY
ORDER BY ApprovalFY ASC;


-- NEW vs EXISTING BUSINESS — Default rate comparison
SELECT CASE 
WHEN NewExist = '1' THEN 'Existing Business'
WHEN NewExist = '2' THEN 'New Business'
ELSE 'Unknown'
END   AS Business_Type,
COUNT(*)   AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)    AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)   AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY NewExist
ORDER BY Default_Rate_Pct DESC;


-- REAL ESTATE BACKED loasn — Term >= 240 months
SELECT 
CASE WHEN Term >= 240 THEN 'Real Estate Backed'
ELSE 'Not Real Estate Backed'
END    AS Loan_Type,
COUNT(*)    AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)    AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2) AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL AND Term IS NOT NULL
GROUP BY Loan_Type
ORDER BY Default_Rate_Pct DESC;


-- LOWDOC — Default rate comparison
SELECT CASE 
WHEN LowDoc = 'Y' THEN 'LowDoc Program'
WHEN LowDoc = 'N' THEN 'Standard Program'
ELSE 'Other / Unknown' END    AS Program_Type, 
COUNT(*)   AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)    AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)    AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY LowDoc
ORDER BY Default_Rate_Pct DESC;


--  TOP 10 BANKS (sum of total loans approved)
SELECT Bank,BankState,COUNT(*)  AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)  AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2) AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL AND Bank IS NOT NULL
GROUP BY Bank, BankState
ORDER BY Total_Loans DESC
LIMIT 10;


-- URBAN vs rural — Default rate by location type
SELECT 
CASE 
WHEN UrbanRural = '1' THEN 'Urban' 
WHEN UrbanRural = '2' THEN 'Rural'
WHEN UrbanRural = '0' THEN 'Undefined' ELSE 'Unknown'END AS Location_Type,
COUNT(*)   AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)  AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)  AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY UrbanRural
ORDER BY Default_Rate_Pct DESC;


-- REVOLVING CREDIT
SELECT 
CASE 
WHEN RevLineCr = 'Y' THEN 'Revolving Credit'
WHEN RevLineCr = 'N' THEN 'Fixed Loan'
ELSE 'Other / Unknown' END  as Credit_Type,
COUNT(*)   AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)    AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)  AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY RevLineCr
ORDER BY Default_Rate_Pct DESC;


-- FRANCHISE ANALYSIS — Default rate comparison
SELECT CASE WHEN FranchiseCode IN ('0', '1', '00000', '00001') THEN 'No Franchise' ELSE 'Franchise' END  AS Franchise_Type,
COUNT(*)  AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) as Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)   AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY Franchise_Type
ORDER BY Default_Rate_Pct DESC;


-- LOAN SIZE BUCKETS — Default rate by loan amount range
SELECT 
CASE
WHEN CAST(REPLACE(REPLACE(REPLACE(DisbursementGross,'$', ''), ',', ''), ' ', '') AS DECIMAL(15,2)) < 50000 then 'Under $50K'
WHEN CAST(REPLACE(REPLACE(REPLACE(DisbursementGross, '$', ''), ',', ''), ' ', '') AS DECIMAL(15,2)) < 150000 THEN '$50K - $150K'
WHEN CAST(REPLACE(REPLACE(REPLACE(DisbursementGross,'$', ''), ',', ''), ' ', '') AS DECIMAL(15,2)) < 500000 THEN '$150K - $500K'
WHEN CAST(REPLACE(REPLACE(REPLACE(DisbursementGross,'$', ''), ',', ''), ' ', '') AS DECIMAL(15,2)) >= 500000 THEN 'Above $500K'
ELSE 'Unknown' END  AS Loan_Size_Bucket,
COUNT(*) AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)    AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)* 100.0 / NULLIF(COUNT(*), 0), 2)  AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL AND DisbursementGross IS NOT NULL
GROUP BY Loan_Size_Bucket
ORDER BY Total_Loans DESC;


-- JOB CREATION IMPACT — Avg jobs created/retained
SELECT CASE 
WHEN MIS_Status = 'CHGOFF' THEN 'Defaulted'
WHEN MIS_Status = 'P I F'    THEN 'Paid In Full' END  AS Loan_Outcome,
COUNT(*)   AS Total_Loans,
ROUND(AVG(NULLIF(CreateJob, 0)), 2)  AS Avg_Jobs_Created,
ROUND(AVG(NULLIF(RetainedJob, 0)), 2)   AS Avg_Jobs_Retained,
SUM(NULLIF(CreateJob, 0))    as Total_Jobs_Created,
SUM(NULLIF(RetainedJob, 0))   AS Total_Jobs_Retained
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY MIS_Status
ORDER BY Total_Loans DESC;

-- BUSINESS SIZE ,Default rate by employee count

SELECT CASE
WHEN CAST(NULLIF(NoEmp, '') AS UNSIGNED) BETWEEN 1  AND 5   THEN '1-5 Employees'
WHEN CAST(NULLIF(NoEmp, '') AS UNSIGNED) BETWEEN 6  AND 20  THEN '6-20 Employees'
WHEN CAST(NULLIF(NoEmp, '') AS UNSIGNED) BETWEEN 21 AND 100 THEN '21-100 Employees'
WHEN CAST(NULLIF(NoEmp, '') AS UNSIGNED) > 100               THEN '100+ Employees'
ELSE 'Unknown' END    AS Business_Size,
COUNT(*)   AS Total_Loans,
SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END)   AS Defaults,
ROUND(SUM(CASE WHEN MIS_Status = 'CHGOFF' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0), 2)  AS Default_Rate_Pct
FROM sba_loans
WHERE MIS_Status IS NOT NULL
GROUP BY Business_Size
ORDER BY Total_Loans DESC;