import json
import os

def top1_sentences_from_report(report_file):
    with open(report_file, 'r') as f:
        report_data = json.load(f)
        
    instances = {}
    seen_counts = {}
    
    expected_methods = ["attnuniondep", "cc", "attribot", "mirage", "hssavg", "tokenshapley"]
    
    for item in report_data.get('details', []):
        example_id = item.get('id')
        methods_data = item.get('methods', {})
        
        occurrence_index = seen_counts.get(example_id, 0)
        group_key = (example_id, occurrence_index)
        
        if group_key not in instances:
            instances[group_key] = {'exampleid': example_id}
            for m in expected_methods:
                instances[group_key][m] = ""
                
        for method in expected_methods:
            if method in methods_data:
                strategies = methods_data[method].get('strategies', {})
                predicted = strategies.get('top_1', {}).get('predicted', [])
                top_1_sentence = predicted[0] if predicted else ""
                instances[group_key][method] = top_1_sentence
        
        seen_counts[example_id] = occurrence_index + 1

    return list(instances.values())

def save_results_to_file(data, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=4)
    print(f"Successfully saved {len(data)} instances to {output_path}")
    
if __name__ == "__main__":
    file1 = ''
    report = '' 
    scrapes = ''
    output_dir = ''

    output_file = os.path.join(output_dir, 'top1_sentences_extracted_msmarco.json')

    top1_sentences = top1_sentences_from_report(report)
    
    # Save the extracted array of dictionaries to a JSON file
    save_results_to_file(top1_sentences, output_file)
    