# Data processing for HECD

Download the Yelp Open Dataset from <https://www.yelp.com/dataset>, and place the four files:
`yelp_academic_dataset_business.json`
`yelp_academic_dataset_review.json`
`yelp_academic_dataset_checkin.json`
`yelp_academic_dataset_user.json` 
into `raw/`. 
Then run 
`step1_extract_city_pair.py` → `step2_build_poi_new.py` → `step3_build_hg_data.py` 
in order to reproduce the four city-pair datasets used in the paper.
