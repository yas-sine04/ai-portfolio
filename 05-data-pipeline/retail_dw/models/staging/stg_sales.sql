select
    item_id,
    cast("timestamp" as date)  as sales_date,
    cast(demand as integer)    as units
from {{ source('raw', 'sales') }}
