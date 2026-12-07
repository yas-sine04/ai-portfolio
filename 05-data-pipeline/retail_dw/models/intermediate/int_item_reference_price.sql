-- Prix de référence = prix médian de l'article sur tout son historique de référencement.
select
    item_id,
    median(sell_price) as reference_price
from {{ ref('stg_prices') }}
where sell_price is not null
group by item_id
