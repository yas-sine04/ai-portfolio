select
    item_id,
    cast("timestamp" as date)        as price_date,
    cast(sell_price as decimal(10,2)) as sell_price,
    cast(snap_CA as boolean)         as snap_ca,
    cast(snap_TX as boolean)         as snap_tx,
    cast(snap_WI as boolean)         as snap_wi
from {{ source('raw', 'prices') }}
