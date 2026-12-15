"""Fixed needle facts for the retrieval benchmark.

Written BEFORE any measurement. `DEV_FACTS` may be used while developing; `TEST_FACTS`
is the held-out set and must only be run for final reporting (never for tuning).

Each fact has one statement inserted into a realistic haystack, a distinctive answer
string used for grading, and three question variants:
  - exact:      reuses the statement's key content words
  - partial:    shares some content words
  - paraphrase: intended to share NO content words with the statement
The benchmark script measures actual content-word overlap per question and reports it,
so mislabeled variants are visible rather than silently counted.
"""
from __future__ import annotations

from typing import Dict, List

Fact = Dict[str, str]

DEV_FACTS: List[Fact] = [
    {
        "statement": "The billing reconciliation job acquires the lock key quarry:lock:v7:ledger before it runs.",
        "answer": "quarry:lock:v7:ledger",
        "exact": "Which lock key does the billing reconciliation job acquire?",
        "partial": "What lock does reconciliation grab first?",
        "paraphrase": "Before settling accounts, what mutex name gets claimed?",
    },
    {
        "statement": "Maria approved moving the team offsite to Lisbon in late April.",
        "answer": "Lisbon",
        "exact": "Where did Maria approve moving the team offsite?",
        "partial": "Which city was the offsite moved to?",
        "paraphrase": "Which destination got the green light for our company retreat?",
    },
    {
        "statement": "The nightly backup job runs at 03:40 UTC on the cold-storage cluster.",
        "answer": "03:40",
        "exact": "What time does the nightly backup job run?",
        "partial": "When does the backup happen each night?",
        "paraphrase": "At what hour are the archival snapshots taken every evening?",
    },
    {
        "statement": "Our vendor contact for the GPU lease is Oksana Brennecke.",
        "answer": "Brennecke",
        "exact": "Who is our vendor contact for the GPU lease?",
        "partial": "Who handles the GPU rental on the vendor side?",
        "paraphrase": "Which person do we talk to about renting graphics cards?",
    },
    {
        "statement": "Latency regressed because the connection pool was capped at 16 sockets.",
        "answer": "16 sockets",
        "exact": "Why did latency regress, and what was the connection pool capped at?",
        "partial": "What limit on the pool caused the slowdown?",
        "paraphrase": "Why did response times get worse?",
    },
    {
        "statement": "The staging database password was rotated to hollow-ember-5521.",
        "answer": "hollow-ember-5521",
        "exact": "What was the staging database password rotated to?",
        "partial": "What is the new staging password?",
        "paraphrase": "What secret do we now use to log into the pre-production DB?",
    },
    {
        "statement": "Dr. Ilse Varga will present the quarterly safety audit on Thursday.",
        "answer": "Ilse Varga",
        "exact": "Who will present the quarterly safety audit?",
        "partial": "Who is giving the safety audit presentation?",
        "paraphrase": "Which physician is going to walk us through the three-month hazard review?",
    },
    {
        "statement": "The warehouse in Tromso ships orders using carrier code NX-77.",
        "answer": "NX-77",
        "exact": "Which carrier code does the warehouse in Tromso use to ship orders?",
        "partial": "What carrier code ships the Tromso orders?",
        "paraphrase": "Which courier identifier does our Arctic distribution center rely on?",
    },
]

TEST_FACTS: List[Fact] = [
    {
        "statement": "The marketing budget for the spring campaign was set at 48,500 euros.",
        "answer": "48,500",
        "exact": "What was the marketing budget for the spring campaign set at?",
        "partial": "How much is the spring campaign budget?",
        "paraphrase": "How much money did we allocate to promotion this season?",
    },
    {
        "statement": "Kofi Mensah is the on-call engineer for the payments service this week.",
        "answer": "Kofi Mensah",
        "exact": "Who is the on-call engineer for the payments service this week?",
        "partial": "Who is on call for payments?",
        "paraphrase": "Whom should I page if checkout breaks in the next few days?",
    },
    {
        "statement": "The firmware update for the thermostat fleet is version 4.12.9.",
        "answer": "4.12.9",
        "exact": "What version is the firmware update for the thermostat fleet?",
        "partial": "Which thermostat firmware version is current?",
        "paraphrase": "What release number should our heating controllers be running?",
    },
    {
        "statement": "Our lease on the Rotterdam office expires on 30 September 2027.",
        "answer": "30 September 2027",
        "exact": "When does our lease on the Rotterdam office expire?",
        "partial": "When does the Rotterdam lease end?",
        "paraphrase": "Until what date can we keep renting the Dutch workplace?",
    },
    {
        "statement": "The wedding reception will be held at Saltmarsh Barn.",
        "answer": "Saltmarsh Barn",
        "exact": "Where will the wedding reception be held?",
        "partial": "What is the reception venue?",
        "paraphrase": "At which location will we party after the marriage ceremony?",
    },
    {
        "statement": "The recommended dosage for the trial drug is 12 milligrams per day.",
        "answer": "12 milligrams",
        "exact": "What is the recommended dosage for the trial drug?",
        "partial": "How much of the trial drug per day?",
        "paraphrase": "How large a daily dose should study participants take?",
    },
    {
        "statement": "The API rate limit for free-tier tenants is 120 requests per minute.",
        "answer": "120 requests",
        "exact": "What is the API rate limit for free-tier tenants?",
        "partial": "How many requests can free-tier users make?",
        "paraphrase": "How often may non-paying customers call our endpoints?",
    },
    {
        "statement": "The shipment of solar panels was delayed by a customs inspection in Antwerp.",
        "answer": "Antwerp",
        "exact": "Where was the shipment of solar panels delayed by a customs inspection?",
        "partial": "Which port held up the solar panel shipment?",
        "paraphrase": "In which city did border officials hold up our photovoltaic delivery?",
    },
    {
        "statement": "Priyanka chose teal and copper as the colors for the new brand identity.",
        "answer": "teal and copper",
        "exact": "Which colors did Priyanka choose for the new brand identity?",
        "partial": "What brand colors were chosen?",
        "paraphrase": "What palette was picked for our refreshed logo and visual style?",
    },
    {
        "statement": "The robot vacuum's battery lasts about 95 minutes on the eco setting.",
        "answer": "95 minutes",
        "exact": "How long does the robot vacuum's battery last on the eco setting?",
        "partial": "What is the vacuum battery runtime?",
        "paraphrase": "How much cleaning time do we get per charge in power-saving mode?",
    },
    {
        "statement": "The board voted to acquire Larkspur Analytics for 3.2 million dollars.",
        "answer": "Larkspur Analytics",
        "exact": "Which company did the board vote to acquire?",
        "partial": "What acquisition did the board approve?",
        "paraphrase": "Which firm are the directors buying?",
    },
    {
        "statement": "The hiking trail to Grey Falls is closed until the bridge is repaired.",
        "answer": "Grey Falls",
        "exact": "Which hiking trail is closed until the bridge is repaired?",
        "partial": "What trail is closed for repairs?",
        "paraphrase": "Which walking route can't we use until a crossing is fixed?",
    },
    {
        "statement": "Ingrid's flight to Reykjavik departs from gate B14.",
        "answer": "B14",
        "exact": "Which gate does Ingrid's flight to Reykjavik depart from?",
        "partial": "What gate is Ingrid's flight?",
        "paraphrase": "Where in the terminal should our colleague board for Iceland?",
    },
    {
        "statement": "The kitchen renovation contractor quoted 18,200 dollars for cabinets and countertops.",
        "answer": "18,200",
        "exact": "What did the kitchen renovation contractor quote for cabinets and countertops?",
        "partial": "How much is the kitchen contractor's quote?",
        "paraphrase": "What price did the builder give us for redoing the cooking area?",
    },
    {
        "statement": "Our Kubernetes cluster autoscaler caps the node pool at 42 nodes.",
        "answer": "42 nodes",
        "exact": "What does the Kubernetes cluster autoscaler cap the node pool at?",
        "partial": "What is the maximum node pool size?",
        "paraphrase": "How many machines can our container orchestration grow to at most?",
    },
    {
        "statement": "The library's rare manuscript collection is stored in vault C under the east wing.",
        "answer": "vault C",
        "exact": "Where is the library's rare manuscript collection stored?",
        "partial": "Where are the rare manuscripts kept?",
        "paraphrase": "In which secure room do we keep the old handwritten books?",
    },
    {
        "statement": "Tomasz renewed the domain registration for five more years with Gandi.",
        "answer": "Gandi",
        "exact": "Which registrar did Tomasz renew the domain registration with?",
        "partial": "Who is our domain registrar?",
        "paraphrase": "With which provider did we extend ownership of our website address?",
    },
    {
        "statement": "The ferry to Hvar leaves Split harbor at 7:15 each morning.",
        "answer": "7:15",
        "exact": "When does the ferry to Hvar leave Split harbor?",
        "partial": "What time is the Hvar ferry?",
        "paraphrase": "At what hour does the boat to the Croatian island depart daily?",
    },
    {
        "statement": "The violin was appraised at 64,000 dollars by Hargreave & Sons.",
        "answer": "64,000",
        "exact": "What was the violin appraised at?",
        "partial": "How much is the violin worth according to the appraisal?",
        "paraphrase": "What value did the experts put on the string instrument?",
    },
    {
        "statement": "Our greenhouse keeps the orchids at 68 percent humidity.",
        "answer": "68 percent",
        "exact": "At what humidity does our greenhouse keep the orchids?",
        "partial": "What humidity are the orchids kept at?",
        "paraphrase": "How moist is the air for the flowering plants under glass?",
    },
    {
        "statement": "The penetration test found an SSRF vulnerability in the image proxy endpoint.",
        "answer": "SSRF",
        "exact": "What vulnerability did the penetration test find in the image proxy endpoint?",
        "partial": "Which flaw was found in the image proxy?",
        "paraphrase": "What security hole did the hired hackers discover in the picture-fetching service?",
    },
    {
        "statement": "Nadia's thesis defense is scheduled for 14 March in room 3.07.",
        "answer": "room 3.07",
        "exact": "Where is Nadia's thesis defense scheduled?",
        "partial": "Which room is Nadia's defense in?",
        "paraphrase": "In what space will our doctoral candidate present her dissertation?",
    },
    {
        "statement": "The bakery switched its flour supplier to Millbrook Grains in January.",
        "answer": "Millbrook Grains",
        "exact": "Which flour supplier did the bakery switch to?",
        "partial": "Who supplies the bakery's flour now?",
        "paraphrase": "From which company does the pastry shop now source its milled wheat?",
    },
    {
        "statement": "The satellite's solar array produces 2.4 kilowatts at peak.",
        "answer": "2.4 kilowatts",
        "exact": "How much does the satellite's solar array produce at peak?",
        "partial": "What is the solar array's peak output?",
        "paraphrase": "How much power does the orbiting craft generate at most from sunlight?",
    },
]
