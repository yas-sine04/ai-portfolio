{{
  config(
    materialized='incremental',
    unique_key=['item_id', 'sales_date'],
    incremental_strategy='delete+insert',
    on_schema_change='fail'
  )
}}
-- Table de faits au grain article x magasin x jour.
-- Incrémentale : à chaque exécution, on ne retraite que les jours postérieurs au dernier chargé
-- (avec 7 jours de recouvrement pour absorber les corrections tardives).
select
    item_id, sku_id, store_id, state_id, dept_id, cat_id,
    sales_date, units, sell_price, revenue, is_promo, is_snap_day
from {{ ref('int_sales_enriched') }}
{% if is_incremental() %}
where sales_date > (select max(sales_date) - interval 7 day from {{ this }})
{% endif %}
