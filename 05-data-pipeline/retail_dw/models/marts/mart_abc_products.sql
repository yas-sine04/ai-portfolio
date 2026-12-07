-- Classification ABC (Pareto) des articles par magasin sur les 365 derniers jours :
-- A = articles qui font les premiers 80 % du CA, B = 80-95 %, C = le reste.
with last_date as (
    select max(sales_date) as d from {{ ref('fct_sales_daily') }}
),
rev as (
    select f.store_id, f.item_id, f.dept_id, sum(f.revenue) as revenue, sum(f.units) as units
    from {{ ref('fct_sales_daily') }} f, last_date
    where f.sales_date > last_date.d - interval {{ var('abc_window_days') }} day
    group by all
),
ranked as (
    select
        *,
        sum(revenue) over (partition by store_id order by revenue desc, item_id
                           rows between unbounded preceding and current row)
            / sum(revenue) over (partition by store_id)                      as cumulative_share,
        revenue / sum(revenue) over (partition by store_id)                  as revenue_share
    from rev
)
select
    *,
    case
        when cumulative_share - revenue_share < {{ var('abc_a_share') }} then 'A'
        when cumulative_share - revenue_share < {{ var('abc_b_share') }} then 'B'
        else 'C'
    end as abc_class
from ranked
