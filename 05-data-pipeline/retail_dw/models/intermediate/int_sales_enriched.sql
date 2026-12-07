-- Grain : article x magasin x jour, uniquement les jours où l'article est référencé (prix connu).
-- Les jours « avant lancement » (prix nul) sont exclus : ce ne sont pas de vraies ventes à zéro.
with sales as (
    select * from {{ ref('stg_sales') }}
),
prices as (
    select * from {{ ref('stg_prices') }}
),
items as (
    select * from {{ ref('stg_items') }}
),
ref_price as (
    select * from {{ ref('int_item_reference_price') }}
)
select
    s.item_id,
    i.sku_id,
    i.dept_id,
    i.cat_id,
    i.store_id,
    i.state_id,
    s.sales_date,
    s.units,
    p.sell_price,
    cast(s.units * p.sell_price as decimal(14,2))                       as revenue,
    r.reference_price,
    p.sell_price < {{ var('promo_threshold') }} * r.reference_price     as is_promo,
    case i.state_id when 'CA' then p.snap_ca when 'TX' then p.snap_tx else p.snap_wi end as is_snap_day
from sales s
join items i using (item_id)
join prices p on p.item_id = s.item_id and p.price_date = s.sales_date
join ref_price r on r.item_id = s.item_id
where p.sell_price is not null
