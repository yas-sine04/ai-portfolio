select
    store_id,
    state_id,
    count(*)                    as n_items_referenced,
    count(distinct dept_id)     as n_departments
from {{ ref('stg_items') }}
group by store_id, state_id
