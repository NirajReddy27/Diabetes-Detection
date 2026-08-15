from app import app, get_db

with app.app_context():
    db = get_db()
    db.execute('DELETE FROM reminders')
    db.execute('DELETE FROM predictions')
    db.execute('DELETE FROM users WHERE email = ?', ('flowcheck@example.com',))
    db.commit()

    with app.test_client() as client:
        print('GET /login', client.get('/login').status_code)
        print('GET /signup', client.get('/signup').status_code)

        res = client.post('/signup', data={
            'full_name': 'Flow Check',
            'email': 'flowcheck@example.com',
            'password': 'Password123',
            'confirm_password': 'Password123'
        }, follow_redirects=False)
        print('POST /signup', res.status_code, res.headers.get('Location'))

        res = client.post('/predict', data={
            'glucose': '140',
            'blood_pressure': '82',
            'bmi': '27.5',
            'age': '45',
            'insulin': '120',
            'remarks': 'Sample check'
        }, follow_redirects=False)
        print('POST /predict', res.status_code)

        print('GET /dashboard', client.get('/dashboard').status_code)
        print('GET /analytics', client.get('/analytics').status_code)
        print('GET /reminders', client.get('/reminders').status_code)
        print('GET /history', client.get('/history').status_code)

        row = db.execute('SELECT id FROM predictions WHERE user_id = (SELECT id FROM users WHERE email = ?)', ('flowcheck@example.com',)).fetchone()
        pred_id = row['id']
        print('GET /history/<id>', client.get(f'/history/{pred_id}').status_code)
        print('GET /history/<id>/analysis', client.get(f'/history/{pred_id}/analysis').status_code)
        print('GET /report/prediction/<id>/pdf', client.get(f'/report/prediction/{pred_id}/pdf').status_code)
