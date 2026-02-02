import plotly.graph_objects as go
from map.loaders import load_gdf
import logging
logger = logging.getLogger(__name__)

mapping_key = {
    "disability": {
        "Not Disabled": 0,
        "Disabled": 1
    },
    "age": {
        'Under 5': "Age_Under_5",
        '5 to 17': "Age_5_to_17",
        '18 to 39': "Age_18_to_39",
        '40 to 64': "Age_40_to_64",
        '65 and over': "Age_65_and_over"
    },
    "transportation": {
        "Access to Transportation": 1,
        "No Access to Transportation": 0
    },
    "income": {
        '0 to 12499': "Income_0_to_12499",
        '12500 to 49999': "Income_12500_to_49999",
        '50000 to 99999': "Income_50000_to_99999",
        '100000 to 149999': "Income_100000_to_149999",
        '150000 and up': "Income_150000_and_up"
    }
}

def create_base_map(user_location):
    """Create the base map with user location."""
    base_map = go.Figure()

    # Adding user locaiton
    base_map.add_trace(
        go.Scattermap(
            lat=[user_location[1]],
            lon=[user_location[0]],
            mode="markers",
            marker=dict(size=12, color="blue"),
            text=["User Location"],
            name="User Location",
            hovertemplate=(
                "<b>User Location</b><br>"
                "Latitude: %{lat}<br>"
                "Longitude: %{lon}<br>"
            ),
            showlegend=True
        )
    )
    # if "Population" in selected_layers:
    gdf = load_gdf("population")
    geojson = gdf[["geometry"]].__geo_interface__
    base_map.add_trace(
        go.Choroplethmap(
            geojson=geojson,  
            locations=gdf.index, 
            z=gdf["Total_Population_bg"],
            colorscale="PuBu",
            marker_opacity=0.45,
            marker_line_width=0.5,
            name="Population",
            colorbar=dict(
                title="Population",
                x=0.82,
                y=0.45,
                len=0.5,
                thickness=15,
            ),
            hovertemplate=(
                "<b>Location:</b> %{location}<br>"
                "<b>Population:</b> %{z}<br>"
            ),
            showlegend=True
        )
    )
    # if "Shelters" in selected_layers:
    gdf = load_gdf("shelters")
    map_center={"lat": gdf.geometry.y.median()+0.07, "lon": gdf.geometry.x.median()}
    marker_colors = ["#f46d43"] * len(gdf)
    base_map.add_trace(
        go.Scattermap(
            lat=gdf["latitude"],
            lon=gdf["longitude"], 
            mode="markers",
            marker=dict(size=9, color=marker_colors),
            text=gdf["Name"],
            name="Shelters",
            hovertemplate=(
                "<b>Shelter Name:</b> %{text}<br>"
            ),
            showlegend=True
        )
    )

    base_map.update_layout(
        map_style="carto-positron", 
        map_zoom=9.5,
        map_center=map_center,
        margin=dict(
            l=0,
            r=0,
            t=0,
            b=0
        ),
        legend=dict(
            title="Legend",  
            x=0.77, 
            y=0.9,
            bgcolor="rgba(255,255,255,0.5)",  
            bordercolor="black", 
            borderwidth=1,  
            orientation="v",  
            font=dict(size=12, color="black")  
        ),
        height=650,
        showlegend=True,
    )
    return base_map, map_center

def get_base_map(user_location):
    base_map, _ = create_base_map(user_location)
    return base_map

def get_center_coordinates(user_location):
    _, map_center = create_base_map(user_location)
    return map_center

def update_map(
    selected_layers, 
    shelter_placement_state,
    lookup_table,
    user_location, 
    time_index, 
    disability=None,
    income=None,
    age=None,
    transportation=None,
    map_center=None
):
    """Update the base map layers based on checkbox selection and time index."""
    base_map = go.Figure()


    ## Adding user locaiton
    base_map.add_trace(
        go.Scattermap(
            lat=[user_location[1]],
            lon=[user_location[0]],
            mode="markers",
            marker=dict(size=12, color="blue"),
            text=["User Location"],
            name="User Location",
            hovertemplate=(
                "<b>User Location</b><br>"
                "Latitude: %{lat}<br>"
                "Longitude: %{lon}<br>"
            ),
            showlegend=True
        )
    )


    ## Selected locations
    for layer in selected_layers:
        #lasy loading of gdfs
        gdf = load_gdf(layer.lower())
        
        logger.info(f"Adding layer: {layer}")
        geojson = gdf[["geometry"]].__geo_interface__

        # Add Population Layer if it doesn't exist
        if layer == "Population":
            base_map.add_trace(
                go.Choroplethmap(
                    geojson=geojson,  
                    locations=gdf.index, 
                    z=gdf["Total_Population_bg"],
                    colorscale="PuBu",
                    marker_opacity=0.45,
                    marker_line_width=0.5,
                    name="Population",
                    colorbar=dict(
                        title="Population",
                        x=0.82,
                        y=0.45,
                        len=0.5,
                        thickness=15,
                    ),
                    hovertemplate=(
                        "<b>Location:</b> %{location}<br>"
                        "<b>Population:</b> %{z}<br>"
                    ),
                    showlegend=True
                )
            )

        # Add Shelters Layer if it doesn't exist
        if layer == "Shelters":            
            # Filter out the shelter placement from the "Shelters" layer
            shelters_to_display = gdf[gdf["Name"] != shelter_placement_state] if shelter_placement_state is not None else gdf
            
            # Adding shelter markers to the map (excluding the placement shelter)
            base_map.add_trace(
                go.Scattermap(
                    lat=shelters_to_display["latitude"],
                    lon=shelters_to_display["longitude"], 
                    mode="markers",
                    marker=dict(size=9, color="#f46d43"),  # Default orange color
                    text=shelters_to_display["Name"],
                    name="Shelters",
                    hovertemplate=(
                        "<b>Shelter Name:</b> %{text}<br>"
                    ),
                    showlegend=True
                )
            )
            
            # Adding shelter placement marker as a separate layer
            if shelter_placement_state is not None:
                placement_shelter = gdf[gdf["Name"] == shelter_placement_state]
                base_map.add_trace(
                    go.Scattermap(
                        lat=placement_shelter["latitude"],
                        lon=placement_shelter["longitude"],
                        mode="markers",
                        marker=dict(size=9, color="#1b7837"),  # Green color for placement shelter
                        text=placement_shelter["Name"],
                        name="Shelter Placement",
                        hovertemplate=(
                            "<b>Shelter Name:</b> %{text}<br>"
                        ),
                        showlegend=True
                    )
                )

        # Add Demand for the current time index if it doesn't exist
        demand_layer_name = f"Demand_{time_index}"
        if layer == "Demand":
            logger.info(f"income, age, disability, transportation: {income}, {age}, {disability}, {transportation}")
            if all(option != "All" for option in [disability, income, age, transportation]):
                label_value = lookup_table[
                    (lookup_table['Disability'] == mapping_key['disability'][disability]) &
                    (lookup_table['Income'] == mapping_key['income'][income]) &
                    (lookup_table['Age_Group'] == mapping_key['age'][age]) &
                    (lookup_table['Transportation'] == mapping_key['transportation'][transportation])
                ]['Label'].iloc[0]
                logger.info(f"label_value: {label_value}")
                base_map.add_trace(
                    go.Choroplethmap(
                        geojson=geojson,  
                        locations=gdf.index, 
                        z=gdf[f'demand_{time_index}_{label_value}'],
                        colorscale="Sunsetdark",
                        marker_opacity=0.45,
                        marker_line_width=0.5,
                        name=layer,  
                        colorbar=dict(
                            title="Demand",
                            x=0.9,
                            y=0.45,
                            len=0.5,
                            thickness=15,
                        ),
                        hovertemplate=(
                            "<b>Location:</b> %{location}<br>"
                            "<b>Demand:</b> %{z}<br>"
                            "<b>Time:</b> %{customdata}"
                        ),
                        customdata=[time_index] * len(gdf),
                        showlegend=True
                    )
                )
            else: 
                base_map.add_trace(
                    go.Choroplethmap(
                        geojson=geojson,  
                        locations=gdf.index, 
                        z=gdf[f'demand_{time_index}'],
                        colorscale="Sunsetdark",
                        marker_opacity=0.45,
                        marker_line_width=0.5,
                        name=layer,  
                        colorbar=dict(
                            title="Demand",
                            x=0.9,
                            y=0.45,
                            len=0.5,
                            thickness=15,
                        ),
                        hovertemplate=(
                            "<b>Location:</b> %{location}<br>"
                            "<b>Demand:</b> %{z}<br>"
                            "<b>Time:</b> %{customdata}"
                        ),
                        customdata=[time_index] * len(gdf),
                        showlegend=True
                    )
                )

        # Add Flood for the current time index if it doesn't exist
        flood_layer_name = f"Flood_{time_index}"
        if layer == "Flood":
            base_map.add_trace(
                go.Choroplethmap(
                    geojson=geojson,  
                    locations=gdf.index, 
                    z=gdf[f'h_{time_index}'],
                    colorscale="Magenta",
                    marker_opacity=0.45,
                    marker_line_width=0.5,
                    name=layer, 
                    showlegend=True,
                    colorbar=dict(
                        title="Flood",
                        x=0.75,
                        y=0.45,
                        len=0.5,
                        thickness=15,
                    ),
                    hovertemplate=(
                        "<b>Location:</b> %{location}<br>"
                        "<b>Flood:</b> %{z}<br>"
                        "<b>Time:</b> %{customdata}"
                    ),
                    customdata=[time_index] * len(gdf)
                )
            )
    
    base_map.update_layout(
        map_style="carto-positron", 
        map_zoom=9.5,
        map_center=map_center,
        # map_center={"lat": user_location[1], "lon": user_location[0]},
        margin=dict(
            l=0,
            r=0,
            t=0,
            b=0
        ),
        legend=dict(
            title="Legend",  
            x=0.77, 
            y=0.9,  
            bgcolor="rgba(255,255,255,0.5)",  
            bordercolor="black", 
            borderwidth=1,  
            orientation="v",  
            font=dict(size=12, color="black")  
        ),
        height=650,
        showlegend=True,
    )
    return base_map