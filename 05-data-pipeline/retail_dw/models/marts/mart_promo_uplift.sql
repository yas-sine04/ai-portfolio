-- Effet des promotions par rayon : ventes moyennes par article-jour en promo vs prix normal.
-- Comparaison intra-article (chaque article est comparé à lui-même) pour éviter le biais de mix.
with per_item as (
    select
        dept_id,
        item_id,
        avg(case when is_promo then units end)       as units_promo,
        avg(case when not is_promo then units end)   as units_regular,
        avg(case when is_promo then sell_price / reference_price end) as promo_price_ratio,
        count(*) filter (where is_promo)             as promo_days
    from {{ ref('int_sales_enriched') }}
    group by dept_id, item_id
    having count(*) filter (where is_promo) >= 7 and count(*) filter (where not is_promo) >= 28
)
select
    dept_id,
    count(*)                                         as n_items,
    sum(promo_days)                                  as promo_item_days,
    round(1 - avg(promo_price_ratio), 4)             as avg_discount,
    round(avg(units_promo), 3)                       as avg_units_promo,
    round(avg(units_regular), 3)                     as avg_units_regular,
    round(median(units_promo / nullif(units_regular, 0)) - 1, 4) as median_uplift
from per_item
group by dept_id
order by dept_id
