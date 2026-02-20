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
            'num_people_in_household': 'Household_Two_people',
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
        "No_Disability_Listed",
        "Disability_Hearing",
        "Disability_Vision"
    }

    num_people = data['num_people_in_household']

    disabled_binary = 0 if data['disability'] in not_disabled else 1

    transport_binary =  0 if data["transportation"] == "Transportation_No_vehicle_available" else 1

    age_val = age_map[data['age']]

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
        0: 'Arthur Ashe/Rock Island (Atlantic Technical College)',
        1: 'Coral Glades High School',
        2: 'New Renaissance Middle School',
        3: 'Monarch High School',
        4: 'Everglades High School',
        5: 'West Broward High School',
        6: 'Lyons Creek Middle School',
        7: 'Pines Middle School',
        8: 'Orange Brook Elementary School',
        9: 'Falcon Cove Middle School',
        10: 'Panther Run Elementary School',
        11: 'Parkside Elementary School',
        12: 'Park Lakes Elementary School',
        13: 'Silver Lakes Elementary School',
        14: 'Park Trails Elementary School',
        15: 'Plantation Elementary School',
        16: 'Liberty Elementary School',
        17: 'Beachside Montessori Village Elementary School',
        18: 'Dolphin Bay Elementary School',
        19: 'T?radewinds Elementary School',
        20: 'Gator Run Elementary School',
        21: 'Coconut Palm Elementary School',
        22: 'Coral Cove Elementary School',
        23: 'Everglades Elementary School',
        24: 'Silver Shores Elementary School',
        25: 'Sunset Lakes Elementary School',
        26: 'Manatee Bay Elementary School',
        27: 'Lakeside Elementary School',
        28: 'Pompano Beach High School',
        29: 'Fox Trail Elementary School',
        30: 'Silver Palms Elementary School',
        31: 'Watkins Elementary School',
        32: 'Hallandale Elementary School (Gulfstream Academy)',
        33: 'Silver Trail Middle School',
        34: 'Challenger Elementary School',
        35: 'McNicol Middle School',
        36: 'BEIT CHABAD',
        37: 'EL SHALOM HAITIAN COMMUNITY CHURCH',
        38: 'DARUL ULOOM INSTITUTE',
        39: 'FORT LAUDERDALE ZEN GROUP',
        40: 'DHAMMALOKA BUDDHIST SOCIETY INCORPORATED',
        41: 'SAINT JOHNS EPISCOPAL CHURCH',
        42: "B'NAI AVIV",
        43: 'CHABAD OF TAMARAC',
        44: 'BIBLE BAPTIST CHURCH',
        45: 'ASSUMPTION CATHOLIC CHURCH',
        46: 'FLAMINGO ROAD BAPTIST CHURCH',
        47: 'CHRISTIAN LIFE CENTER',
        48: 'CHRIST CHURCH UNITED METHODIST',
        49: 'CORAL RIDGE PRESBYTERIAN CHURCH',
        50: 'CALVARY CHAPEL',
        51: 'FIRST BAPTIST CHURCH',
        52: 'SOUTH FLORIDA CHURCH OF CHRIST',
        53: 'ABUNDANT LIFE CHRISTIAN CENTRE',
        54: 'ABUNDANT LIVING MINISTRIES',
        55: 'SAINT DAVID CATHOLIC CHURCH',
        56: 'FIRST BAPTIST AT WESTON',
        57: 'GETHSEMANE MISSIONARY BAPTIST CHURCH',
        58: 'FIRST BAPTIST CHURCH OF SOUTHWEST BROWARD',
        59: 'COMMUNITY CHRISTIAN CHURCH',
        60: 'FIRST PRESBYTERIAN CHURCH OF FORT LAUDERDALE',
        61: 'THE CHURCH OF JESUS CHRIST OF LATTER DAY SAINTS - HOLLYWOOD HILLS (SPANISH) WARD',
        62: 'FIRST BAPTIST CHURCH PINEY GROVE INCORPORATED',
        63: 'SHERIDAN HILLS BAPTIST CHURCH',
        64: 'THE CHURCH OF JESUS CHRIST OF LATTER DAY SAINTS - HOLLYWOOD WARD',
        65: 'THE CHURCH OF JESUS CHRIST OF LATTER DAY SAINTS - MIRAMAR (DEAF) BRANCH',
        66: "SAINT ANDREW'S EPISCOPAL CHURCH",
        67: 'SAINT AMBROSE EPISCOPAL CHURCH',
        68: 'CHURCH OF THE INTERCESSION',
        69: 'ALL SAINTS EPISCOPAL CHURCH',
        70: 'HOLY SACRAMENT EPISCOPAL CHURCH',
        71: 'SAINT GEORGE ROMAN CATHOLIC CHURCH',
        72: 'SAINT HENRY CATHOLIC CHURCH',
        73: 'SAINT ANDREW CATHOLIC CHURCH',
        74: 'OUR LADY OF MERCY CHURCH - DEERFIELD BEACH',
        75: 'SAINT AMBROSE CHURCH',
        76: 'BLESSED SACRAMENT CHURCH',
        77: 'SAINT ANTHONY CATHOLIC CHURCH',
        78: 'SAINT SEBASTIAN CHURCH',
        79: 'SAINT STEPHEN CHURCH',
        80: 'SAN ISIDRO CATHOLIC CHURCH',
        81: 'SAINT COLEMAN CHURCH',
        82: 'SAINT GABRIEL CATHOLIC CHURCH',
        83: 'ALL SAINTS CATHOLIC CHURCH',
        84: 'SAINT BARTHOLOMEW CATHOLIC CHURCH',
        85: 'DIVINE MERCY CATHOLIC CHURCH',
        86: 'OUR LADY OF CZESTOCHOWA CHURCH',
        87: 'BLESSED JOHN XXIII CATHOLIC CHURCH',
        88: 'OUR LADY OF HEALTH CATHOLIC CHURCH',
        89: 'BLESSED JOHN XXIII CATHOLIC CHURCH',
        90: 'EBENEZER MISSIONARY BAPTIST CHURCH',
        91: 'SAINT EDWARD CATHOLIC CHURCH',
        92: 'CHRIST COVENANT CHURCH',
        93: 'ANTIOCH MISSIONARY BAPTIST CHURCH',
        94: 'SRI SARASWATI DEVI MANDIR OF OAKLAND PARK',
        95: 'SAINT MARY MAGDALENE EPISCOPAL CHURCH',
        96: 'CHRIST CHURCH PRESBYTERIAN CHURCH AMERICA',
        97: 'EVERGREEN MISSIONARY BAPTIST CHURCH',
        98: 'HOPEWELL MISSIONARY BAPTIST CHURCH',
        99: 'SAINT RUTH MISSIONARY BAPTIST CHURCH',
        100: 'GOLDEN HEIGHTS CHURCH OF CHRIST',
        101: 'CHRIST THE ROCK COMMUNITY CHURCH',
        102: 'MOUNT NEBO MISSIONARY BAPTIST CHURCH',
        103: 'NEW BETHEL BAPTIST CHURCH',
        104: 'MOUNT ZION MISSIONARY BAPTIST CHURCH',
        105: 'SAINT ELIZABETH OF HUNGARY CHURCH',
        106: 'SAINT VINCENT CHURCH',
        107: 'OUR LADY QUEEN OF MARTYRS CHURCH',
        108: 'SAINT JAMES IN THE HILLS EPISCOPAL CHURCH',
        109: 'NOSSA SENHORA APARECIDA CATHOLIC MISSION',
        110: 'THE ANGLICAN EPISCOPAL CHURCH OF THE ATONEMENT',
        111: 'INTERNATIONAL BUDDHIST PROGRESS SOCIETY MIAMI',
        112: 'FLORIDA NATURE AND CULTURE CENTER',
        113: 'SHAW TEMPLE AFRICAN METHODIST EPISCOPAL ZION CHURCH INCORPORATED',
        114: 'CHICKEE BAPTIST CHURCH',
        115: 'FIRST CHURCH UNITED METHODIST OF CORAL SPRINGS',
        116: 'SAINT JEROME CHURCH',
        117: 'SAINT HELEN CHURCH',
        118: 'PEMBROKE ROAD BAPTIST CHURCH',
        119: 'FIRST CHURCH WEST',
        120: 'OASIS CHURCH',
        121: 'SHIVA VISHNU TEMPLE OF SOUTH FLORIDA',
        122: 'OPEN DOOR BAPTIST CHURCH OF FORT LAUDERDALE INCORPORATED',
        123: 'PINES BAPTIST CHURCH',
        124: 'NEW HOPE COMMUNITY CHURCH',
        125: 'SIKH SOCIETY OF FLORIDA GURUDWARA',
        126: 'ISLAMIC SOCIETY OF THE UNIVERSITY OF MIAMI',
        127: 'CORNERSTONE COMMUNITY BAPTIST CHURCH',
        128: 'SAINT ANDREWS PRESBYTERIAN CHURCH',
        129: 'FLORIDA HINDU ORGANIZATION INCORPORATED',
        130: 'FAITH BAPTIST CHURCH',
        131: 'SAINT BONIFACE CATHOLIC CHURCH',
        132: 'CHABAD OF NORTH EAST BROWARD',
        133: 'CONGREGATION MIGDAL DAVID',
        134: 'RAMAT SHALOM',
        135: "CONGREGATION L'BNAI BABA SALI",
        136: 'CHABAD OF NORTHEAST HOLLYWOOD AND DANIA',
        137: 'CONGREGATION AHAVAT SHALOM',
        138: 'CHABAD OF CORAL SPRINGS',
        139: 'CENTURY PINES JEWISH CENTER',
        140: 'FORT LAUDERDALE BAPTIST CHURCH',
        141: 'TEMPLE BETH AM',
        142: 'CHABAD LUBAVITCH OF WESTON',
        143: 'CHABAD OF PARKLAND',
        144: 'CHABAD OUTREACH CENTER OF EMERALD HILLS',
        145: 'TAO - THE SOUTH FLORIDA CENTER FOR JEWISH RENEWAL',
        146: 'CHABAD LUBAVITCH OF COCONUT CREEK AND WEST POMPANO BEACH',
        147: 'CHABAD OF WALNUT CREEK',
        148: 'ALVIN S GROSS CORAL SPRINGS JEWISH COMMUNITY CENTER BRANCH - SOREF JEWISH COMMUNITY CENTER',
        149: 'WEST BROWARD JEWISH CENTER',
        150: 'CHABAD OF SOUTHWEST BROWARD',
        151: 'SYNAGOGUE OF INVERRARY - CHABAD',
        152: 'CHABAD OF WEST PARKLAND',
        153: 'TEMPLE SHOLOM',
        154: 'YOUNG ISRAEL OF DEERFIELD BEACH',
        155: 'CHABAD OF DEERFIELD BEACH',
        156: 'YOUNG ISRAEL OF HOLLYWOOD - FORT LAUDERDALE',
        157: 'CHABAD LUBAVITCH OF LAS OLAS',
        158: 'CHABAD LUBAVITCH OF FORT LAUDERDALE',
        159: 'NEW JERUSALEM MISSIONARY BAPTIST CHURCH OF HOLLYWOOD INCORPORATED',
        160: 'CHABAD OF PLANTATION',
        161: 'CHABAD OF NOVA UNIVERSITY',
        162: 'CHABAD OCEAN SYNAGOGUE',
        163: 'TEMPLE BETH ISRAEL',
        164: 'CONGREGATION TIFERET RAFAEL SEPHARDIC JEWISH CENTER OF PLANTATION',
        165: 'YOUNG ISRAEL OF PEMBROKE PINES',
        166: 'HOLLYWOOD COMMUNITY SYNAGOGUE - CHABAD',
        167: "B'NAI SEPHARDIM - SHAARE SHALOM OF HOLLYWOOD",
        168: 'BETH AHM ISRAEL',
        169: 'MASJID AL-IMAN',
        170: 'SAINT BONAVENTURE CATHOLIC CHURCH',
        171: 'SAINT PIUS X ROMAN CATHOLIC CHURCH',
        172: 'SAINT CLEMENT CHURCH',
        173: 'MASJID JAMAAT AL-MUMINEEN',
        174: 'SAINT PAUL LUTHERAN CHURCH',
        175: 'SAINT MALACHY CATHOLIC CHURCH',
        176: 'FIRST PRESBYTERIAN CHURCH OF CORAL SPRINGS AND MARGATE',
        177: 'SAINT JOSEPH HAITIAN MISSION',
        178: 'SAINT BERNARD CATHOLIC CHURCH',
        179: 'FIRST BAPTIST CHURCH OF POMPANO BEACH',
        180: 'FIRST BAPTIST BRAZILIAN CHURCH OF SOUTH FLORIDA',
        181: 'SOUTH FLORIDA HINDU TEMPLE',
        182: 'ISLAMIC CENTER OF SOUTH FLORIDA',
        183: 'PLANTATION UNITED METHODIST CHURCH',
        184: 'GRACE BAPTIST CHURCH',
        185: 'FIRST FORT LAUDERDALE HAITIAN BAPTIST',
        186: 'SAINT MAXIMILIAN KOLBE CATHOLIC CHURCH',
        187: 'FIRST PRESBYTERIAN CHURCH',
        188: 'DROLMA KADAMPA BUDDHIST CENTER',
        189: 'NUR UL ISLAM OF SOUTH FLORIDA INCORPORATED',
        190: 'RIO VISTA COMMUNITY CHURCH',
        191: 'TUBTEN KUNGA CENTER FOR WISDOM CULTURE',
        192: 'SAINT ELIZABETH ANN SETON CHURCH',
        193: 'SAINT MAURICE CATHOLIC CHURCH',
        194: 'SAINT BERNADETTE CATHOLIC CHURCH',
        195: 'FIRST EVANGELICAL LUTHERAN CHURCH',
        196: 'ROFFEI SHALOM FELLOWSHIP',
        197: 'LITTLE FLOWER CHURCH',
        198: 'SAINT GREGORY THE GREAT CATHOLIC CHURCH',
        199: 'SAINT JOHN THE BAPTIST CHURCH',
        200: 'NATIVITY PARISH',
        201: 'CHURCH BY THE GLADES',
        202: 'SAINT CHRISTOPHER EPISCOPAL CHURCH',
        203: 'MOUNT OLIVE BAPTIST CHURCH',
        204: 'IMMANUEL BAPTIST CHURCH'
    }

    return shelter_map[shelter_id]