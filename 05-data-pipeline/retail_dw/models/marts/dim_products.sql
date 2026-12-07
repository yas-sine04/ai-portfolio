-- Une ligne par produit (SKU), tous magasins confondus.
select
    sku_id,
    any_value(dept_id)                  as dept_id,
    any_value(cat_id)                   as cat_id,
    min(sales_date)                     as first_listed_date,
    sum(units)                          as lifetime_units,
    sum(revenue)                        as lifetime_revenue,
    round(avg(sell_price), 2)           as avg_price,
    count(distinct store_id)            as n_stores
from {{ ref('int_sales_enriched') }}
group by sku_id
