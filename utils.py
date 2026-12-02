
def json_logger(results, n_run):

    json_log = {
        "LoRA": {"": ""},
        "DoRA": {"": ""},
        "Init[AB]": {"": ""},
        "MiLoRA": {"": ""},
        "PiSSA": {"": ""}
    }

    for method, result in results.items():
        json_template[method]["Learning Rate"] = result

    with open(f"{n_run} data.json", "w", encoding="utf-8") as f:
        json.dump(json_log, f, indent=4, ensure_ascii=False)
    
    print(json_log)
    return

def csv_logger(results, n_run):
    pass

def np_viz(results, n_run, title):
    pass