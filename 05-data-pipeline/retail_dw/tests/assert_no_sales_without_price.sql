{{ config(severity='warn') }}
-- Qualité source : des ventes > 0 un jour sans prix indiqueraient un problème de référentiel.
select s.item_id, s.sales_date, s.units
from {{ ref('stg_sales') }} s
left join {{ ref('stg_prices') }} p on p.item_id = s.item_id and p.price_date = s.sales_date
where s.units > 0 and p.sell_price is null
