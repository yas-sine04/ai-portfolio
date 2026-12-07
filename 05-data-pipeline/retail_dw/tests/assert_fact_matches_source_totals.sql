-- Réconciliation : aucune unité vendue ne doit être perdue entre la source et la table de faits
-- (hors jours sans prix, exclus par construction et qui doivent avoir 0 vente).
with src as (
    select sum(s.units) as units
    from {{ ref('stg_sales') }} s
    join {{ ref('stg_prices') }} p on p.item_id = s.item_id and p.price_date = s.sales_date
    where p.sell_price is not null
),
fct as (
    select sum(units) as units from {{ ref('fct_sales_daily') }}
)
select src.units as source_units, fct.units as fact_units
from src, fct
where src.units != fct.units
