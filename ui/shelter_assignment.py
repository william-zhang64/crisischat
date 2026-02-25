import numpy as np
from tqdm import tqdm
from copy import deepcopy
import geopandas as gpd
import gurobipy as gp
import pickle
import pandas as pd
from shapely.geometry import Point



def run_optimizer(params, demand_users, demand_non_users, user_info):

    I = params["I"]
    N_Shelt = params["N_Shelt"]
    K = params["K"]
    L = params["L"]
    i_user = user_info['i']
    k_user = user_info['k']
    num_people = user_info['num_people']

    def greedy_shelter(demand):
        x = np.zeros((I, N_Shelt, K), dtype=np.int16)

        closest_shelter = np.argmin(params['c'][:,:,0], axis=1)
        for i in range(I):
            j = closest_shelter[i]
            x[i, j, :] = demand[i, :]

        return x

    # Assign non users greedily
    greedy_star = greedy_shelter(demand_non_users)

    nearest_shelters = np.argpartition(params["c"][:, :, 0], params["nearest_count"] - 1, axis=1)[:, :params["nearest_count"]]
    allowed_pairs = set()
    used_shelters = set()
    for i in range(I):
        for j in nearest_shelters[i]:
            j_int = int(j)
            allowed_pairs.add((i, j_int))
            used_shelters.add(j_int)
    used_shelters = sorted(used_shelters)
    incoming = {j: [] for j in used_shelters}
    for i in range(I):
        for j in nearest_shelters[i]:
            incoming[int(j)].append(i)

    m = gp.Model()
    m.Params.OutputFlag = 0

    x_index = [(i, j, k) for (i, j) in allowed_pairs for k in range(K)]
    z_index = [(j, l) for j in used_shelters for l in range(L)]

    x = m.addVars(x_index, lb=0)
    z = m.addVars(z_index, lb=0)
    u = m.addVars(nearest_shelters[i_user], vtype=gp.GRB.BINARY)

    # Demand satisfaction for users
    for i in range(I):
        for k in range(K):
            m.addConstr(gp.quicksum(x[i, int(j), k] for j in nearest_shelters[i]) == demand_users[i, k])

    # Demand satisfcation for current user
    m.addConstr(gp.quicksum(u[int(j)] for j in nearest_shelters[i_user]) == 1)

    # Capacity constraints per shelter and resource type
    for j in used_shelters:
        for l in range(L):
            m.addConstr(
                z[j, l] >=
                gp.quicksum(x[i, j, k] * params["Q"][k, l] for i in incoming[j] for k in range(K))
                + gp.quicksum(greedy_star[i, j, k] * params["Q"][k, l] for i in incoming[j] for k in range(K))
                + (u[j] * num_people * params["Q"][k_user, l] if j in u else 0)
                - params["R"][j, l]
            )

    # Objective
    obj = gp.quicksum(params["c"][i, j, k] * x[i, j, k] for (i, j) in allowed_pairs for k in range(K))
    obj += gp.quicksum(params["c"][i_user, j, k_user] * u[j] for j in nearest_shelters[i_user])
    obj += gp.quicksum(params["P"][l] * z[j, l] for j in used_shelters for l in range(L))
    m.setObjective(obj, gp.GRB.MINIMIZE)
    m.optimize()

    if m.status == gp.GRB.OPTIMAL or m.status == gp.GRB.TIME_LIMIT:
        for j in nearest_shelters[i_user]:
            if u[int(j)].X == 1:
                return int(j)
    else:
        print(f"Warning: Optimization failed with status {m.status}, falling back to greedy")
        return nearest_shelters[i_user][0]



def shelter_assignment(data: dict) -> str:
    """
    Assigns a shelter to a household based on user data.

    Parameters:
    -----------
    data : dict
        A dictionary containing information about users in the household. It includes details for all members.
        Example input:
        {
            'num_people_in_household': 2, 
            'age': ['Age_18_to_29', 'Age_50_to_64'],
            'disability': ['Disability_Hearing'],
            'medical_need': ['no_medical_need'],
            'transportation': ['Transportation_Vehicle_available'],
            'pets': ['has_pet'],
            'user_location': [-80.29903303592779, 26.407383906307814],
            'time': 0
        }
        Notes:
        - Fields with multiple values and single values (e.g., `disability`) are represented as lists.
        - If the user doesn't provide a field, it will be an empty list.

    Returns:
    --------
    str
        The name or identifier of the assigned shelter.
    """
    print("Received data for shelter assignment:", data)
    # Placeholder implementation for shelter assignment logic

    region_gdf = gpd.read_file("data/output.geojson")

    age_map = {'Age_Under_5':'Age_0_to_17',
              'Age_5_to_17':'Age_0_to_17',
              'Age_18_to_29':'Age_18_to_39',
              'Age_30_to_39':'Age_18_to_39',
              'Age_40_to_49':'Age_40_to_64',
              'Age_50_to_64':'Age_40_to_64',
              'Age_65_and_over':'Age_65_and_over'}

    not_disabled = {
        "No_Disability",
        "Disability_Hearing",
        "Disability_Vision"
    }

    num_people = data['num_people_in_household']

    # original: disabled_binary = 0 if data['disability'] in not_disabled else 1
    disabled_binary = 0 if any(disability in not_disabled for disability in data['disability']) else 1

    transport_binary =  0 if data["transportation"] == "Transportation_No_vehicle_available" else 1
    # original: age_val = age_map[data['age']]
    age_val = age_map[data['age'][0]] if data['age'] else None
    print(age_val)
    # TODO replace
    income_val = 'Income_12500_to_49999'

    class_tuple = (disabled_binary, income_val, transport_binary, age_val)

    class_map = {
        (0, 'Income_12500_to_49999', 0, 'Age_0_to_17'): 0, #hard-coding it for now...
        (0, 'Income_12500_to_49999', 0, 'Age_18_to_39'): 1,
        (0, 'Income_12500_to_49999', 0, 'Age_40_to_64'): 2,
        (0, 'Income_12500_to_49999', 0, 'Age_65_and_over'): 3,
        (0, 'Income_12500_to_49999', 1, 'Age_0_to_17'): 4,
        (0, 'Income_12500_to_49999', 1, 'Age_18_to_39'): 5,
        (0, 'Income_12500_to_49999', 1, 'Age_40_to_64'): 6,
        (0, 'Income_12500_to_49999', 1, 'Age_65_and_over'): 7,
        (0, 'Income_50000_to_99999', 0, 'Age_0_to_17'): 8,
        (0, 'Income_50000_to_99999', 0, 'Age_18_to_39'): 9,
        (0, 'Income_50000_to_99999', 0, 'Age_40_to_64'): 10,
        (0, 'Income_50000_to_99999', 0, 'Age_65_and_over'): 11,
        (0, 'Income_50000_to_99999', 1, 'Age_0_to_17'): 12,
        (0, 'Income_50000_to_99999', 1, 'Age_18_to_39'): 13,
        (0, 'Income_50000_to_99999', 1, 'Age_40_to_64'): 14,
        (0, 'Income_50000_to_99999', 1, 'Age_65_and_over'): 15,
        (0, 'Income_100000_and_up', 0, 'Age_0_to_17'): 16,
        (0, 'Income_100000_and_up', 0, 'Age_18_to_39'): 17,
        (0, 'Income_100000_and_up', 0, 'Age_40_to_64'): 18,
        (0, 'Income_100000_and_up', 0, 'Age_65_and_over'): 19,
        (0, 'Income_100000_and_up', 1, 'Age_0_to_17'): 20,
        (0, 'Income_100000_and_up', 1, 'Age_18_to_39'): 21,
        (0, 'Income_100000_and_up', 1, 'Age_40_to_64'): 22,
        (0, 'Income_100000_and_up', 1, 'Age_65_and_over'): 23,
        (1, 'Income_12500_to_49999', 0, 'Age_0_to_17'): 24,
        (1, 'Income_12500_to_49999', 0, 'Age_18_to_39'): 25,
        (1, 'Income_12500_to_49999', 0, 'Age_40_to_64'): 26,
        (1, 'Income_12500_to_49999', 0, 'Age_65_and_over'): 27,
        (1, 'Income_12500_to_49999', 1, 'Age_0_to_17'): 28,
        (1, 'Income_12500_to_49999', 1, 'Age_18_to_39'): 29,
        (1, 'Income_12500_to_49999', 1, 'Age_40_to_64'): 30,
        (1, 'Income_12500_to_49999', 1, 'Age_65_and_over'): 31,
        (1, 'Income_50000_to_99999', 0, 'Age_0_to_17'): 32,
        (1, 'Income_50000_to_99999', 0, 'Age_18_to_39'): 33,
        (1, 'Income_50000_to_99999', 0, 'Age_40_to_64'): 34,
        (1, 'Income_50000_to_99999', 0, 'Age_65_and_over'): 35,
        (1, 'Income_50000_to_99999', 1, 'Age_0_to_17'): 36,
        (1, 'Income_50000_to_99999', 1, 'Age_18_to_39'): 37,
        (1, 'Income_50000_to_99999', 1, 'Age_40_to_64'): 38,
        (1, 'Income_50000_to_99999', 1, 'Age_65_and_over'): 39,
        (1, 'Income_100000_and_up', 0, 'Age_0_to_17'): 40,
        (1, 'Income_100000_and_up', 0, 'Age_18_to_39'): 41,
        (1, 'Income_100000_and_up', 0, 'Age_40_to_64'): 42,
        (1, 'Income_100000_and_up', 0, 'Age_65_and_over'): 43,
        (1, 'Income_100000_and_up', 1, 'Age_0_to_17'): 44,
        (1, 'Income_100000_and_up', 1, 'Age_18_to_39'): 45,
        (1, 'Income_100000_and_up', 1, 'Age_40_to_64'): 46,
        (1, 'Income_100000_and_up', 1, 'Age_65_and_over'): 47
    }

    user_class = class_map[class_tuple]

    t_arrive = data['time']

    point = gpd.GeoDataFrame(
        geometry=[Point(data['user_location'][0], data['user_location'][1])],
        crs="EPSG:4326"
    )
    point = point.to_crs("EPSG:32617") #hardcoded crs
    point_geom = point.geometry.iloc[0]
    match = region_gdf[region_gdf.contains(point_geom)]

    user_region_id = match.iloc[0]["cluster_label"] if not match.empty else None

    with open('data/constants.pkl', 'rb') as f:
        constants = pickle.load(f)
    constants["nearest_count"] = 10 # larger value improve performance but increase runtime, can tune this

    if t_arrive == 0:
        demand_users = constants["pred_user"][t_arrive,:,:]
        demand_non_users = constants["pred_demand"][t_arrive,:,:] - demand_users
    else:
        demand_users = constants["pred_user"][t_arrive,:,:] - constants["pred_user"][t_arrive-1,:,:]
        demand_non_users = constants["pred_demand"][t_arrive,:,:] - constants["pred_demand"][t_arrive-1,:,:] - demand_users
    demand_users = demand_users.T
    demand_non_users = demand_non_users.T

    user_info = {
        "i": user_region_id,
        "k": user_class,
        "num_people": num_people
    }

    shelter_id = run_optimizer(constants, demand_users, demand_non_users, user_info)

    #hard-coded shelter id -> shelter name map...

    shelter_map = {
        0: "Arthur Ashe/Rock Island (Atlantic Technical College)",
        1: "Coral Glades High School",
        2: "New Renaissance Middle School",
        3: "Monarch High School",
        4: "Everglades High School",
        5: "West Broward High School",
        6: "Lyons Creek Middle School",
        7: "Pines Middle School",
        8: "Orange Brook Elementary School",
        9: "Falcon Cove Middle School",
        10: "Panther Run Elementary School",
        11: "Parkside Elementary School",
        12: "Park Lakes Elementary School",
        13: "Silver Lakes Elementary School",
        14: "Park Trails Elementary School",
        15: "Plantation Elementary School",
        16: "Liberty Elementary School",
        17: "Beachside Montessori Village Elementary School",
        18: "Dolphin Bay Elementary School",
        19: "T?Radewinds Elementary School",
        20: "Gator Run Elementary School",
        21: "Coconut Palm Elementary School",
        22: "Coral Cove Elementary School",
        23: "Everglades Elementary School",
        24: "Silver Shores Elementary School",
        25: "Sunset Lakes Elementary School",
        26: "Manatee Bay Elementary School",
        27: "Lakeside Elementary School",
        28: "Pompano Beach High School",
        29: "Fox Trail Elementary School",
        30: "Silver Palms Elementary School",
        31: "Watkins Elementary School",
        32: "Hallandale Elementary School (Gulfstream Academy)",
        33: "Silver Trail Middle School",
        34: "Challenger Elementary School",
        35: "Mcnicol Middle School",
        36: "Beit Chabad",
        37: "El Shalom Haitian Community Church",
        38: "Darul Uloom Institute",
        39: "Fort Lauderdale Zen Group",
        40: "Dhammaloka Buddhist Society Incorporated",
        41: "Saint Johns Episcopal Church",
        42: "B'Nai Aviv",
        43: "Chabad Of Tamarac",
        44: "Bible Baptist Church",
        45: "Assumption Catholic Church",
        46: "Flamingo Road Baptist Church",
        47: "Christian Life Center",
        48: "Christ Church United Methodist",
        49: "Coral Ridge Presbyterian Church",
        50: "Calvary Chapel",
        51: "First Baptist Church",
        52: "South Florida Church Of Christ",
        53: "Abundant Life Christian Centre",
        54: "Abundant Living Ministries",
        55: "Saint David Catholic Church",
        56: "First Baptist At Weston",
        57: "Gethsemane Missionary Baptist Church",
        58: "First Baptist Church Of Southwest Broward",
        59: "Community Christian Church",
        60: "First Presbyterian Church Of Fort Lauderdale",
        61: "The Church Of Jesus Christ Of Latter Day Saints - Hollywood Hills (Spanish) Ward",
        62: "First Baptist Church Piney Grove Incorporated",
        63: "Sheridan Hills Baptist Church",
        64: "The Church Of Jesus Christ Of Latter Day Saints - Hollywood Ward",
        65: "The Church Of Jesus Christ Of Latter Day Saints - Miramar (Deaf) Branch",
        66: "Saint Andrew'S Episcopal Church",
        67: "Saint Ambrose Episcopal Church",
        68: "Church Of The Intercession",
        69: "All Saints Episcopal Church",
        70: "Holy Sacrament Episcopal Church",
        71: "Saint George Roman Catholic Church",
        72: "Saint Henry Catholic Church",
        73: "Saint Andrew Catholic Church",
        74: "Our Lady Of Mercy Church - Deerfield Beach",
        75: "Saint Ambrose Church",
        76: "Blessed Sacrament Church",
        77: "Saint Anthony Catholic Church",
        78: "Saint Sebastian Church",
        79: "Saint Stephen Church",
        80: "San Isidro Catholic Church",
        81: "Saint Coleman Church",
        82: "Saint Gabriel Catholic Church",
        83: "All Saints Catholic Church",
        84: "Saint Bartholomew Catholic Church",
        85: "Divine Mercy Catholic Church",
        86: "Our Lady Of Czestochowa Church",
        87: "Blessed John Xxiii Catholic Church",
        88: "Our Lady Of Health Catholic Church",
        89: "Blessed John Xxiii Catholic Church",
        90: "Ebenezer Missionary Baptist Church",
        91: "Saint Edward Catholic Church",
        92: "Christ Covenant Church",
        93: "Antioch Missionary Baptist Church",
        94: "Sri Saraswati Devi Mandir Of Oakland Park",
        95: "Saint Mary Magdalene Episcopal Church",
        96: "Christ Church Presbyterian Church America",
        97: "Evergreen Missionary Baptist Church",
        98: "Hopewell Missionary Baptist Church",
        99: "Saint Ruth Missionary Baptist Church",
        100: "Golden Heights Church Of Christ",
        101: "Christ The Rock Community Church",
        102: "Mount Nebo Missionary Baptist Church",
        103: "New Bethel Baptist Church",
        104: "Mount Zion Missionary Baptist Church",
        105: "Saint Elizabeth Of Hungary Church",
        106: "Saint Vincent Church",
        107: "Our Lady Queen Of Martyrs Church",
        108: "Saint James In The Hills Episcopal Church",
        109: "Nossa Senhora Aparecida Catholic Mission",
        110: "The Anglican Episcopal Church Of The Atonement",
        111: "International Buddhist Progress Society Miami",
        112: "Florida Nature And Culture Center",
        113: "Shaw Temple African Methodist Episcopal Zion Church Incorporated",
        114: "Chickee Baptist Church",
        115: "First Church United Methodist Of Coral Springs",
        116: "Saint Jerome Church",
        117: "Saint Helen Church",
        118: "Pembroke Road Baptist Church",
        119: "First Church West",
        120: "Oasis Church",
        121: "Shiva Vishnu Temple Of South Florida",
        122: "Open Door Baptist Church Of Fort Lauderdale Incorporated",
        123: "Pines Baptist Church",
        124: "New Hope Community Church",
        125: "Sikh Society Of Florida Gurudwara",
        126: "Islamic Society Of The University Of Miami",
        127: "Cornerstone Community Baptist Church",
        128: "Saint Andrews Presbyterian Church",
        129: "Florida Hindu Organization Incorporated",
        130: "Faith Baptist Church",
        131: "Saint Boniface Catholic Church",
        132: "Chabad Of North East Broward",
        133: "Congregation Migdal David",
        134: "Ramat Shalom",
        135: "Congregation L'Bnai Baba Sali",
        136: "Chabad Of Northeast Hollywood And Dania",
        137: "Congregation Ahavat Shalom",
        138: "Chabad Of Coral Springs",
        139: "Century Pines Jewish Center",
        140: "Fort Lauderdale Baptist Church",
        141: "Temple Beth Am",
        142: "Chabad Lubavitch Of Weston",
        143: "Chabad Of Parkland",
        144: "Chabad Outreach Center Of Emerald Hills",
        145: "Tao - The South Florida Center For Jewish Renewal",
        146: "Chabad Lubavitch Of Coconut Creek And West Pompano Beach",
        147: "Chabad Of Walnut Creek",
        148: "Alvin S Gross Coral Springs Jewish Community Center Branch - Soref Jewish Community Center",
        149: "West Broward Jewish Center",
        150: "Chabad Of Southwest Broward",
        151: "Synagogue Of Inverrary - Chabad",
        152: "Chabad Of West Parkland",
        153: "Temple Sholom",
        154: "Young Israel Of Deerfield Beach",
        155: "Chabad Of Deerfield Beach",
        156: "Young Israel Of Hollywood - Fort Lauderdale",
        157: "Chabad Lubavitch Of Las Olas",
        158: "Chabad Lubavitch Of Fort Lauderdale",
        159: "New Jerusalem Missionary Baptist Church Of Hollywood Incorporated",
        160: "Chabad Of Plantation",
        161: "Chabad Of Nova University",
        162: "Chabad Ocean Synagogue",
        163: "Temple Beth Israel",
        164: "Congregation Tiferet Rafael Sephardic Jewish Center Of Plantation",
        165: "Young Israel Of Pembroke Pines",
        166: "Hollywood Community Synagogue - Chabad",
        167: "B'Nai Sephardim - Shaare Shalom Of Hollywood",
        168: "Beth Ahm Israel",
        169: "Masjid Al-Iman",
        170: "Saint Bonaventure Catholic Church",
        171: "Saint Pius X Roman Catholic Church",
        172: "Saint Clement Church",
        173: "Masjid Jamaat Al-Mumineen",
        174: "Saint Paul Lutheran Church",
        175: "Saint Malachy Catholic Church",
        176: "First Presbyterian Church Of Coral Springs And Margate",
        177: "Saint Joseph Haitian Mission",
        178: "Saint Bernard Catholic Church",
        179: "First Baptist Church Of Pompano Beach",
        180: "First Baptist Brazilian Church Of South Florida",
        181: "South Florida Hindu Temple",
        182: "Islamic Center Of South Florida",
        183: "Plantation United Methodist Church",
        184: "Grace Baptist Church",
        185: "First Fort Lauderdale Haitian Baptist",
        186: "Saint Maximilian Kolbe Catholic Church",
        187: "First Presbyterian Church",
        188: "Drolma Kadampa Buddhist Center",
        189: "Nur Ul Islam Of South Florida Incorporated",
        190: "Rio Vista Community Church",
        191: "Tubten Kunga Center For Wisdom Culture",
        192: "Saint Elizabeth Ann Seton Church",
        193: "Saint Maurice Catholic Church",
        194: "Saint Bernadette Catholic Church",
        195: "First Evangelical Lutheran Church",
        196: "Roffei Shalom Fellowship",
        197: "Little Flower Church",
        198: "Saint Gregory The Great Catholic Church",
        199: "Saint John The Baptist Church",
        200: "Nativity Parish",
        201: "Church By The Glades",
        202: "Saint Christopher Episcopal Church",
        203: "Mount Olive Baptist Church",
        204: "Immanuel Baptist Church"
    }

    return shelter_map[shelter_id]
