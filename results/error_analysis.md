# Error analysis (test split, first seed of each model)

## Average precision per genre

| Genre | Training movies | tfidf-lr | text-only | image-only | fusion | fusion-moddrop |
|---|---|---|---|---|---|---|
| Drama | 8424 | 79.6 | 80.8 | 71.8 | 82.2 | 82.1 |
| Comedy | 5108 | 70.4 | 68.1 | 65.5 | 74.8 | 74.7 |
| Romance | 3226 | 53.6 | 52.2 | 40.3 | 52.7 | 52.7 |
| Thriller | 3113 | 60.3 | 58.7 | 47.3 | 63.3 | 63.2 |
| Crime | 2293 | 63.9 | 62.9 | 34.2 | 62.3 | 63.6 |
| Action | 2155 | 62.5 | 60.0 | 45.8 | 63.8 | 64.2 |
| Adventure | 1611 | 52.1 | 52.8 | 34.6 | 53.5 | 53.2 |
| Horror | 1603 | 72.5 | 69.9 | 46.8 | 74.8 | 74.8 |
| Documentary | 1234 | 83.9 | 77.7 | 24.1 | 76.5 | 76.6 |
| Mystery | 1231 | 41.4 | 39.5 | 18.1 | 39.7 | 39.6 |
| Sci-Fi | 1212 | 69.3 | 68.8 | 33.0 | 70.7 | 71.2 |
| Fantasy | 1162 | 46.6 | 45.7 | 25.4 | 45.3 | 46.1 |
| Family | 978 | 55.6 | 52.6 | 49.5 | 62.8 | 61.3 |
| War | 806 | 63.7 | 67.1 | 21.6 | 67.9 | 68.4 |
| Biography | 788 | 35.5 | 41.2 | 8.8 | 39.8 | 37.5 |
| History | 680 | 31.9 | 39.4 | 13.2 | 38.9 | 40.8 |
| Music | 634 | 53.3 | 56.9 | 10.3 | 53.6 | 53.7 |
| Animation | 586 | 41.7 | 48.7 | 64.4 | 72.4 | 70.2 |
| Musical | 503 | 24.7 | 26.5 | 17.7 | 30.2 | 28.6 |
| Western | 423 | 77.0 | 74.4 | 36.8 | 72.7 | 72.2 |
| Sport | 379 | 65.8 | 66.1 | 18.3 | 66.5 | 66.6 |
| Short | 281 | 21.9 | 22.3 | 11.5 | 25.9 | 23.2 |
| Film-Noir | 202 | 15.8 | 12.6 | 9.3 | 20.3 | 21.5 |

## The poster helped: true genres whose probability rose most when the poster was added

| Movie | Genre | Text only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| Robin Hood | Animation | 0.01 | 0.99 | Comedy, Romance, Adventure, Family, Animation | Prince John, an immature lion, rules England as heartlessly tyrannical regent for his crusader brother John L… |
| The Little Mermaid: Ariel's Beginning | Animation | 0.01 | 0.97 | Drama, Fantasy, Family, Animation, Musical | The kingdom of Atlantica where music is forbidden, the youngest daughter of King Triton, named Ariel, discove… |
| Mater and the Ghostlight | Family | 0.01 | 0.96 | Family, Animation, Short | At night, all around town, Mater the disheveled tow truck is causing havoc, playing tricks, disturbing the pe… |
| Kronk's New Groove | Animation | 0.00 | 0.95 | Comedy, Romance, Family, Animation, Musical | Kronk cooks up a get-rich-quick scheme to impress his Dad, whom he can never please. But when things go wrong… |
| Silverado | Western | 0.04 | 1.00 | Drama, Crime, Action, Western | In 1880, four men travel together to the city of Silverado. They come across many dangers before they finally… |
| Hi-Yo Silver | Western | 0.03 | 0.98 | Western | Edited version of the 1938 Republic serial "The Lone Ranger." |
| Hjælp! Jeg er en fisk | Animation | 0.04 | 0.98 | Drama, Comedy, Adventure, Sci-Fi, Fantasy, Family, Animation | Siblings; Fly & Stella together with their child genius cousin Chuck Charles, encounter reclusive biologist/c… |
| Igor | Animation | 0.02 | 0.96 | Comedy, Fantasy, Family, Animation | In a world filled with Mad Scientists and Evil Inventions, one talented evil scientist's hunch-backed lab ass… |
| Mater and the Ghostlight | Animation | 0.04 | 0.98 | Family, Animation, Short | At night, all around town, Mater the disheveled tow truck is causing havoc, playing tricks, disturbing the pe… |
| The Drawn Together Movie: The Movie! | Animation | 0.01 | 0.94 | Comedy, Mystery, Animation | Eight housemates on a fake animated reality TV show realize they've been canceled and set off on a journey to… |

## The poster misled: wrong genres whose probability rose most

| Movie | Genre | Text only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| King Solomon's Mines | Western | 0.00 | 0.94 | Romance, Action, Adventure, Fantasy | An adventurous quest for a treasure hidden in King Solomon's mines, based on H. Rider Haggard's timeless tale. |
| Oh Heavenly Dog | Family | 0.05 | 0.97 | Comedy, Crime, Mystery, Fantasy | Browning is a PI with a bad cold, who's sent to investigate a case by a mysterious client.He stumbles across … |
| The Great Muppet Caper | Animation | 0.01 | 0.89 | Comedy, Crime, Mystery, Family, Musical | A jewel thief has steals a priceless diamond necklace from Lady Holiday, and reporters Kermit the Frog, Fozzi… |
| Ole dole doff | Comedy | 0.07 | 0.95 | Drama | A weak and tormented teacher is pushed to the limit by his obnoxious students. |
| Officer Down | Action | 0.02 | 0.89 | Drama, Crime | In Bridgeport, Connecticut, Detective David 'Cal' Callahan is a family man, married to Alexandra with a teena… |
| Silentium | Comedy | 0.02 | 0.89 | Thriller, Crime | A man who accused a catholic bishop of abusing him when he was a child dies in the Austrian city Salzburg. Ev… |
| Only Angels Have Wings | Animation | 0.03 | 0.89 | Drama, Romance, Adventure | When the ship San Luis makes a stop at the port of Barranca, to deliver mailbags and load bananas, cabaret si… |
| Less Than Zero | Comedy | 0.08 | 0.94 | Drama, Crime | Clay, an eighteen-year-old freshman, comes back from his first term at a college in New Hampshire to spend hi… |
| Spencer's Mountain | Western | 0.03 | 0.88 | Drama, Family | Clay Spencer, his wife Olivia Spencer and their nine children are the third and fourth generations of Spencer… |
| Amu | Action | 0.06 | 0.90 | Drama | Amu is the story of Kaju, a twenty-one-year-old Indian American woman who returns to India to visit her famil… |

## The poster hurt: true genres whose probability fell most

| Movie | Genre | Text only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| Garfield | Animation | 0.93 | 0.01 | Comedy, Fantasy, Family, Animation | Garfield, who competes with a dog named Odie for the affection and attention of their human master, Jon Arbuc… |
| The Salvation | Western | 0.99 | 0.10 | Drama, Western | In 1870s America, a peaceful American settler kills his family's murderer which unleashes the fury of a notor… |
| Anna ot 6 do 18 | Documentary | 0.95 | 0.05 | Documentary, Biography | Director Nikita Mikhalkov documents the history of Russia from 1980 to 1991 by annually asking his daughter A… |
| Thirst | Drama | 0.95 | 0.07 | Drama, Horror | Two couples roll their truck in the desert 80 miles away from anywhere. |
| The Mask You Live In | Documentary | 0.99 | 0.10 | Documentary | Explores how our culture's narrow definition of masculinity is harming our boys, men and society at large and… |
| Empire of Dreams: The Story of the 'Sta… | Documentary | 0.97 | 0.13 | Documentary, Sci-Fi, History | The most comprehensive look at the making of the Star Wars trilogy ever produced. This 2 and a half hour spec… |
| West of Memphis | Documentary | 0.95 | 0.11 | Crime, Documentary | West of Memphis is an examination of a failure of justice in Arkansas. The documentary tells the hitherto unk… |
| The Sea of Grass | Western | 0.98 | 0.18 | Drama, Western | This western begins with St. Louis resident Lutie Cameron (Katharine Hepburn) marrying New Mexico cattleman C… |
| The Awakening | Horror | 0.82 | 0.03 | Horror | An American archaeologist is in Egypt with his pregnant wife, searching for the tomb of a long-lost Egyptian … |
| Wish Me Away | Documentary | 0.92 | 0.13 | Documentary, Biography, Music | After a lifetime of hiding, Chely Wright becomes the first commercial country music singer to come out as gay… |

## Most confident wrong genres of the fusion model

Read these critically: some are arguably missing labels in the dataset, not model mistakes.

| Movie | Predicted (wrong) | Probability | True genres | Plot |
|---|---|---|---|---|
| David Holzman's Diary | Documentary | 1.00 | Drama, Comedy | This fake documentary which appears quite real on the surface is about a young man making a movie about his e… |
| La Luna | Family | 1.00 | Animation, Short | A fable of a young boy who is coming of age in the most peculiar of circumstances. Tonight is the very first … |
| A Short Film About John Bolton | Documentary | 1.00 | Short | A documentary film crew takes a look at the inspiration behind artist John Bolton's painting. |
| Bill Burr: Let It Go | Documentary | 1.00 | Comedy | LET IT GO represents the culmination of material I developed on the road from 2008-2009. |
| The Business | Comedy | 1.00 | Drama, Thriller, Crime | Set in the Thatcher era with the cool sounds of the 80's, THE BUSINESS is an action packed gangster flick set… |
| The Work of Director Michel Gondry | Documentary | 1.00 | Music | A look at the work of director Michel Gondry, through his music videos, short films, and commercials. |
| Drones | Sci-Fi | 1.00 | Comedy | A man discovers a universal threat to his life, job and the planet. |
| The Ugly Duckling and Me! | Family | 1.00 | Comedy, Animation | This modern version of Hans Christian Andersen's fairytale is charming. Ratso is a streetwise chancer of a ra… |
| Liv & Ingmar | Drama | 1.00 | Documentary | The 42 year long relationship between legendary actress Liv Ullmann and master filmmaker Ingmar Bergman. |
| The Art of the Steal | Action | 1.00 | Comedy, Crime | Crunch Calhoun (Kurt Russell), a third rate motorcycle daredevil and semi-reformed art thief, agrees to get b… |

## Does the number of genres matter?

| True genres per movie | Movies | Genres predicted (mean) | Movies with no genre predicted |
|---|---|---|---|
| 1 | 1804 | 2.10 | 0.2% |
| 2 | 2446 | 2.46 | 0.1% |
| 3 | 2059 | 2.80 | 0.1% |
| 4+ | 1490 | 3.17 | 0.1% |

## fusion: average precision per genre when an input is missing

| Genre | Both inputs | Plot missing | Poster missing |
|---|---|---|---|
| Documentary | 76.5 | 18.1 | 75.9 |
| Sport | 66.5 | 13.0 | 65.5 |
| War | 67.9 | 15.2 | 67.5 |
| Music | 53.6 | 6.0 | 54.9 |
| Sci-Fi | 70.7 | 26.6 | 66.2 |
| Western | 72.7 | 32.1 | 70.3 |
| Crime | 62.3 | 25.3 | 63.3 |
| Horror | 74.8 | 42.3 | 67.0 |
| Biography | 39.8 | 8.2 | 39.1 |
| History | 38.9 | 10.2 | 38.0 |
| Fantasy | 45.3 | 20.4 | 42.4 |
| Adventure | 53.5 | 28.9 | 52.1 |
| Action | 63.8 | 39.2 | 58.2 |
| Mystery | 39.7 | 15.2 | 38.0 |
| Thriller | 63.3 | 42.1 | 58.3 |
| Romance | 52.7 | 36.9 | 50.0 |
| Family | 62.8 | 47.5 | 47.8 |
| Short | 25.9 | 11.4 | 18.8 |
| Musical | 30.2 | 16.6 | 19.6 |
| Drama | 82.2 | 69.2 | 78.2 |
| Film-Noir | 20.3 | 8.0 | 10.4 |
| Comedy | 74.8 | 62.8 | 65.7 |
| Animation | 72.4 | 64.3 | 38.4 |

## fusion-moddrop: average precision per genre when an input is missing

| Genre | Both inputs | Plot missing | Poster missing |
|---|---|---|---|
| Documentary | 76.6 | 22.2 | 74.4 |
| War | 68.4 | 14.9 | 68.2 |
| Sport | 66.6 | 19.1 | 65.1 |
| Music | 53.7 | 8.4 | 55.4 |
| Sci-Fi | 71.2 | 29.9 | 68.8 |
| Western | 72.2 | 31.1 | 68.6 |
| Crime | 63.6 | 30.6 | 63.8 |
| Horror | 74.8 | 43.0 | 68.7 |
| Biography | 37.5 | 8.2 | 39.6 |
| History | 40.8 | 12.8 | 37.6 |
| Mystery | 39.6 | 16.3 | 38.4 |
| Fantasy | 46.1 | 23.4 | 44.5 |
| Adventure | 53.2 | 31.6 | 52.2 |
| Action | 64.2 | 43.6 | 58.5 |
| Thriller | 63.2 | 43.9 | 58.7 |
| Family | 61.3 | 45.2 | 48.5 |
| Romance | 52.7 | 38.6 | 51.4 |
| Film-Noir | 21.5 | 8.5 | 10.0 |
| Musical | 28.6 | 16.4 | 21.0 |
| Comedy | 74.7 | 63.5 | 67.6 |
| Drama | 82.1 | 71.2 | 78.9 |
| Short | 23.2 | 13.3 | 13.5 |
| Animation | 70.2 | 61.9 | 37.2 |
