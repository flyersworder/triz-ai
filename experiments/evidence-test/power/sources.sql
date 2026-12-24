-- 90 question sources (role = source) and 2,000 database patents (role = database)
WITH pool AS (
  SELECT publication_number AS id, family_id, filing_date, country_code, kind_code, publication_date,
    (SELECT text FROM UNNEST(title_localized) WHERE language='en' LIMIT 1) AS title,
    (SELECT text FROM UNNEST(abstract_localized) WHERE language='en' LIMIT 1) AS abstract,
    (SELECT name FROM UNNEST(assignee_harmonized) LIMIT 1) AS assignee,
    (SELECT STRING_AGG(DISTINCT SUBSTR(code,1,4)) FROM UNNEST(cpc)) AS cpcs
  FROM `patents-public-data.patents.publications`
  WHERE country_code='US' AND (
      (kind_code IN ('B1','B2') AND filing_date BETWEEN 20050101 AND 20231231)
      OR (kind_code='A1' AND publication_date >= 20260301 AND filing_date >= 20240901))
    AND EXISTS (SELECT 1 FROM UNNEST(cpc) WHERE REGEXP_CONTAINS(code, r'^(H02M(1|3|5|7)/|H03K17/)'))
), src AS (
  SELECT * FROM pool WHERE kind_code='A1' AND LENGTH(abstract) > 300 AND title IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (PARTITION BY family_id ORDER BY publication_date) = 1
  ORDER BY FARM_FINGERPRINT(id) LIMIT 90
), db AS (
  SELECT * FROM pool WHERE kind_code IN ('B1','B2') AND LENGTH(abstract) > 200 AND title IS NOT NULL
    AND family_id NOT IN (SELECT family_id FROM src)
  QUALIFY ROW_NUMBER() OVER (PARTITION BY family_id ORDER BY filing_date) = 1
), db2 AS (SELECT *, COUNT(*) OVER () AS pool_size FROM db ORDER BY FARM_FINGERPRINT(id) LIMIT 2000)
SELECT 'source' AS role, id, family_id, filing_date, title, abstract, assignee, cpcs, 0 AS pool_size FROM src
UNION ALL
SELECT 'database', id, family_id, filing_date, title, abstract, assignee, cpcs, pool_size FROM db2
