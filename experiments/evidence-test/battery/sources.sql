-- 2,000 database patents. The 30 question sources come from an earlier local set of 100 patents.

WITH src AS (
  SELECT DISTINCT family_id FROM `patents-public-data.patents.publications` WHERE publication_number IN ('US-2025055113-A1','US-2025055072-A1','US-2025046909-A1','US-2025055078-A1','US-2025054991-A1','US-2025054989-A1','US-2025055064-A1','US-2025055069-A1','US-2025055055-A1','US-2025042220-A1','US-2025046904-A1','US-2025050973-A1','US-2025055048-A1','US-2025038166-A1','US-2025046853-A1','US-2025054995-A1','US-2025046918-A1','US-2025055156-A1','US-2025055080-A1','US-2025038169-A1','US-2025055039-A1','US-2025042683-A1','US-2025055134-A1','US-2025046881-A1','US-2025046865-A1','US-2025046846-A1','US-2025047228-A1','US-2025046887-A1','US-2025046936-A1','US-2025048012-A1')
), pool AS (
  SELECT publication_number AS id, family_id, filing_date,
    (SELECT text FROM UNNEST(title_localized) WHERE language='en' LIMIT 1) AS title,
    (SELECT text FROM UNNEST(abstract_localized) WHERE language='en' LIMIT 1) AS abstract,
    (SELECT name FROM UNNEST(assignee_harmonized) LIMIT 1) AS assignee,
    (SELECT STRING_AGG(DISTINCT SUBSTR(code,1,4)) FROM UNNEST(cpc)) AS cpcs
  FROM `patents-public-data.patents.publications`
  WHERE country_code='US' AND kind_code IN ('B1','B2') AND filing_date BETWEEN 20050101 AND 20231231
    AND EXISTS (SELECT 1 FROM UNNEST(cpc) WHERE REGEXP_CONTAINS(code, r'^(H01M(2|4|10|50)/|B60L(50|53|58)/|H02J7/)'))
)
SELECT p.*, COUNT(*) OVER () AS pool_size FROM pool p
WHERE LENGTH(abstract) > 200 AND title IS NOT NULL
  AND family_id NOT IN (SELECT family_id FROM src)
QUALIFY ROW_NUMBER() OVER (PARTITION BY family_id ORDER BY filing_date) = 1
ORDER BY FARM_FINGERPRINT(id) LIMIT 2000
