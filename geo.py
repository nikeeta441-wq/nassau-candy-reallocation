"""Static geography helpers: factory sites, state/province centroids, distance maths."""
import numpy as np

FACTORIES = {
    "Lot's O' Nuts":     (32.881893, -111.768036),
    "Wicked Choccy's":   (32.076176, -81.088371),
    "Sugar Shack":       (48.11914,  -96.18115),
    "Secret Factory":    (41.446333, -90.565487),
    "The Other Factory": (35.1175,   -89.971107),
}

# Current (legacy) product -> factory assignment, as supplied in the brief
PRODUCT_FACTORY = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows":         "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious":    "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate":        "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy":                       "Sugar Shack",
    "SweeTARTS":                         "Sugar Shack",
    "Nerds":                             "Sugar Shack",
    "Fun Dip":                           "Sugar Shack",
    "Fizzy Lifting Drinks":              "Sugar Shack",
    "Everlasting Gobstopper":            "Secret Factory",
    "Hair Toffee":                       "The Other Factory",
    "Lickable Wallpaper":                "Secret Factory",
    "Wonka Gum":                         "Secret Factory",
    "Kazookles":                         "The Other Factory",
}

# Approximate geographic centroids (lat, lon) of every state / province in the data
STATE_XY = {
 'Alabama':(32.8,-86.8),'Alberta':(54.5,-115.0),'Arizona':(34.2,-111.7),'Arkansas':(34.9,-92.4),
 'British Columbia':(54.0,-125.0),'California':(37.2,-119.5),'Colorado':(39.0,-105.5),
 'Connecticut':(41.6,-72.7),'Delaware':(39.0,-75.5),'District of Columbia':(38.9,-77.0),
 'Florida':(28.6,-82.4),'Georgia':(32.7,-83.4),'Idaho':(44.4,-114.6),'Illinois':(40.0,-89.2),
 'Indiana':(39.9,-86.3),'Iowa':(42.1,-93.5),'Kansas':(38.5,-98.4),'Kentucky':(37.5,-85.3),
 'Louisiana':(31.1,-92.0),'Maine':(45.4,-69.2),'Manitoba':(55.0,-97.5),'Maryland':(39.0,-76.8),
 'Massachusetts':(42.3,-71.8),'Michigan':(44.3,-85.4),'Minnesota':(46.3,-94.3),
 'Mississippi':(32.7,-89.7),'Missouri':(38.4,-92.5),'Montana':(47.0,-109.6),
 'Nebraska':(41.5,-99.8),'Nevada':(39.3,-116.6),'New Brunswick':(46.5,-66.4),
 'New Hampshire':(43.7,-71.6),'New Jersey':(40.1,-74.7),'New Mexico':(34.4,-106.1),
 'New York':(42.9,-75.5),'Newfoundland and Labrador':(53.5,-60.0),'North Carolina':(35.6,-79.4),
 'North Dakota':(47.5,-100.5),'Nova Scotia':(45.0,-63.0),'Ohio':(40.3,-82.8),
 'Oklahoma':(35.6,-97.5),'Ontario':(50.0,-85.0),'Oregon':(43.9,-120.6),
 'Pennsylvania':(40.9,-77.8),'Prince Edward Island':(46.4,-63.3),'Quebec':(52.0,-72.0),
 'Rhode Island':(41.7,-71.5),'Saskatchewan':(54.0,-106.0),'South Carolina':(33.9,-80.9),
 'South Dakota':(44.4,-100.2),'Tennessee':(35.9,-86.4),'Texas':(31.5,-99.3),
 'Utah':(39.3,-111.7),'Vermont':(44.0,-72.7),'Virginia':(37.5,-78.8),
 'Washington':(47.4,-120.5),'West Virginia':(38.6,-80.6),'Wisconsin':(44.6,-90.0),
 'Wyoming':(43.0,-107.5),
}

def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in miles (vectorised)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))

def distance(factory, state):
    flat, flon = FACTORIES[factory]
    slat, slon = STATE_XY[state]
    return float(haversine(flat, flon, slat, slon))
