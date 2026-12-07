-- Pour chaque magasin, la part cumulée du dernier article doit valoir 100 %.
select store_id, max(cumulative_share) as max_share
from {{ ref('mart_abc_products') }}
group by store_id
having abs(max(cumulative_share) - 1) > 1e-6
