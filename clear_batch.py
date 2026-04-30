import openai
import os

client = openai.OpenAI()
def clear_all_paginated_batches():
    after = None
    total_cancelled = 0
    
    while True:
        # Fetch the next page of batches
        response = client.batches.list(limit=100, after=after)
        batches = response.data
        
        if not batches:
            break
            
        for batch in batches:
            if batch.status in ["validating", "pending", "in_progress"]:
                print(f"Cancelling {batch.id}...")
                client.batches.cancel(batch.id)
                total_cancelled += 1
        
        # Set the pointer to the last ID on this page to get the next page
        after = batches[-1].id
        
        # If we get fewer than 100, we've reached the end of the history
        if len(batches) < 100:
            break

    print(f"Done. Total cancelled: {total_cancelled}")
def clear_batch_queue():
    # 1. Fetch the list of batches
    # You can increase the limit if you have a massive amount of historical batches
    batches = client.batches.list(limit=50)
    
    active_statuses = ["validating", "pending", "in_progress"]
    cleared_count = 0

    print("Checking for enqueued batches...")

    for batch in batches.data:
        if batch.status in active_statuses:
            print(f"Cancelling Batch: {batch.id} | Status: {batch.status}")
            try:
                client.batches.cancel(batch.id)
                cleared_count += 1
            except Exception as e:
                print(f"Failed to cancel {batch.id}: {e}")

    if cleared_count == 0:
        print("No active batches found in the last 50 entries.")
    else:
        print(f"\nSuccessfully initiated cancellation for {cleared_count} batches.")
        print("Note: It may take up to 10 minutes for OpenAI to release the token quota.")

if __name__ == "__main__":
    clear_batch_queue()
    clear_all_paginated_batches()
