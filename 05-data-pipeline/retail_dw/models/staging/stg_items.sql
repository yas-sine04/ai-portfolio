select
    item_id,
    sku_id,
    dept_id,
    cat_id,
    store_id,
    state_id
from {{ source('raw', 'items') }}
