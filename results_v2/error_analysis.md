# Version 2 error analysis (test split, first seed)

Counts below use a probability of 0.5 as the decision line for both models.

Genre decisions the poster fixed: 7286. Broke: 3916. Wrong with and without it: 8525.

| Genre | Fixed | Broke | Net |
|---|---|---|---|
| Comedy | 1012 | 440 | +572 |
| Drama | 932 | 493 | +439 |
| Romance | 668 | 347 | +321 |
| Animation | 313 | 38 | +275 |
| Mystery | 397 | 153 | +244 |
| Thriller | 542 | 323 | +219 |
| Horror | 335 | 133 | +202 |
| Adventure | 381 | 205 | +176 |
| Family | 309 | 148 | +161 |
| Action | 417 | 261 | +156 |
| Biography | 250 | 107 | +143 |
| Sci-Fi | 190 | 112 | +78 |
| Fantasy | 229 | 152 | +77 |
| Film-Noir | 159 | 87 | +72 |
| Western | 101 | 39 | +62 |
| Crime | 253 | 197 | +56 |
| Short | 141 | 85 | +56 |
| Documentary | 126 | 93 | +33 |
| Sport | 43 | 24 | +19 |
| Musical | 171 | 158 | +13 |
| Music | 75 | 65 | +10 |
| War | 87 | 87 | +0 |
| History | 155 | 169 | -14 |

## The poster helped: true genres whose probability rose most

| Movie | Genre | Plot only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| Gekijô-ban hagane no renkinjutsushi: Sh… | Animation | 0.02 | 1.00 | Drama, Action, Adventure, Animation | Edward Elric, the Fullmetal Alchemist, is on the other side of the gate. He has befriended someone … |
| Omoide no Mânî | Animation | 0.02 | 0.98 | Drama, Mystery, Family, Animation | A young girl is sent to the country for health reasons, where she meets an unlikely friend in the f… |
| Rupan sansei: Kariosutoro no shiro | Animation | 0.01 | 0.96 | Adventure, Fantasy, Family, Animation | After pulling off a heist at a Monaco Casino, Lupin and Jigen soon discovered that they just stole … |
| Kanojo to kanojo no neko | Animation | 0.01 | 0.96 | Drama, Animation, Short | A lonely young woman adopts a cat on a rainy day. |
| First Squad: The Moment of Truth | Animation | 0.05 | 1.00 | Drama, Action, War, History, Animation | Set during the opening days of World War II on the Eastern Front. Its main cast are a group of Sovi… |
| Ookami kodomo no Ame to Yuki | Animation | 0.03 | 0.98 | Drama, Fantasy, Family, Animation | College student Hana falls in love with another student who turns out to be a werewolf, who dies in… |
| Kronk's New Groove | Animation | 0.06 | 0.99 | Comedy, Romance, Family, Animation, Musical | Kronk cooks up a get-rich-quick scheme to impress his Dad, whom he can never please. But when thing… |
| An American Tail: Fievel Goes West | Western | 0.04 | 0.98 | Adventure, Family, Animation, Musical, Western | Some time after the Mousekewitz's have settled in America, they find that they are still having pro… |
| American Zombie | Horror | 0.05 | 0.98 | Drama, Comedy, Horror | Pic documents the daily lives of a small community of the living deceased who make their home in Lo… |
| Le magasin des suicides | Animation | 0.00 | 0.93 | Comedy, Animation, Musical | A family-run shop that sells everything you need to take your own life finds it hard to focus on bu… |

## The poster misled: wrong genres whose probability rose most

| Movie | Genre | Plot only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| The Three Musketeers | Western | 0.01 | 0.92 | Drama, Romance, Action, Adventure | The hectic adventures of D'Artagnan, a young provincial noble who just comes to Paris to enter the … |
| The Return of the King | Family | 0.06 | 0.97 | Action, Adventure, Fantasy, Animation, Musical | This film adapts the final book of the Lord of the Rings Trilogy where the Hobbits, Frodo and Samwi… |
| Green Ice | Sci-Fi | 0.08 | 0.99 | Romance, Adventure | A down on his luck engineer gets involved in an adventure with a mysterious woman and an emerald ma… |
| The Road to Ruin | Film-Noir | 0.00 | 0.90 | Drama | A young girl gets involved with a crowd that smokes marijuana, drinks and has sex. She winds up an … |
| Arctic Tale | Animation | 0.07 | 0.96 | Documentary, Family | Two narratives -- the life cycle of a mother walrus and her calf, and the life of a polar bear and … |
| Joseph and the Amazing Technicolor Drea… | Family | 0.06 | 0.96 | Musical | The Narrator draws a school audience repeatedly into a very 20th century 'Technicolor' production o… |
| Taras Bulba | Western | 0.07 | 0.96 | Drama, Romance, Adventure, War, History | The Cossacks of Eastern Europe join the Poles to rid the Turks from the Steps of Europe. In return … |
| Sabotage | Film-Noir | 0.06 | 0.94 | Thriller | Mr. Verloc, a cinema owner, is part of a gang of saboteurs in London. He lives with his wife, Sylvy… |
| Muhammad Ali's Greatest Fight | Documentary | 0.08 | 0.96 | Drama | In 1964, world champion boxer Muhammad Ali requested exemption from the military draft based on his… |
| Star Wars Uncut: Director's Cut | Animation | 0.07 | 0.95 | Action, Sci-Fi | In 2009, Casey Pugh asked thousands of Internet users to remake "Star Wars: A New Hope" into a fan … |

## The poster hurt: true genres whose probability fell most

| Movie | Genre | Plot only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| My Boyfriend's Back | Horror | 0.98 | 0.12 | Comedy, Romance, Horror, Fantasy | Johnny is a teenager like everyone else. He's in love with a beautiful girl named Missy, but he can… |
| Billy Blazes, Esq. | Western | 0.98 | 0.13 | Comedy, Western, Short | The mining town of Peaceful Vale is a rough place, and sheriff 'Gun Shy' Gallagher can do little ab… |
| Station West | Western | 0.86 | 0.03 | Romance, Action, Mystery, Western | Dick Powell stars as Haven, a government private investigator assigned to investigate the murders o… |
| The Seventh Sign | Horror | 0.91 | 0.09 | Drama, Thriller, Horror, Fantasy | In Haiti, the sea and the life-form die; in the Middle East, a town is frozen. These are signs of t… |
| Dead Birds | Western | 0.94 | 0.12 | Thriller, Horror, Western | In Civil War-era Alabama, a band of outlaws takes refuge at an abandoned plantation after robbing a… |
| Coma | Horror | 0.93 | 0.11 | Drama, Thriller, Horror, Mystery | Dr Susan Wheeler is devastated when her best friend is pronounced brain dead after minor surgery at… |
| Maidentrip | Adventure | 0.89 | 0.08 | Adventure, Documentary, Biography | 14-year-old Laura Dekker sets out on a two-year voyage in pursuit of her dream to become the younge… |
| Goodbye Lover | Comedy | 0.91 | 0.13 | Comedy, Thriller, Crime, Mystery | Ben and Sandra are hot and provocative lovers, but Sandra is unfortunately married to Ben's younger… |
| Pitch Black | Horror | 0.84 | 0.06 | Horror, Sci-Fi | The space transport vessel "Hunter-Gratzner" carrying 40 people on-board crashes on a desert planet… |
| Cooperstown | Sport | 0.92 | 0.15 | Drama, Sport | A baseball pitcher who never had quite the professional career he dreamed about is visited by the g… |

## Most confident wrong genres of the fusion model (some may be missing labels)

| Movie | Genre | Plot only | Fusion | True genres | Plot |
|---|---|---|---|---|---|
| The Work of Director Michel Gondry | Documentary | 1.00 | 1.00 | Music | A look at the work of director Michel Gondry, through his music videos, short films, and commercial… |
| In Passing | Documentary | 1.00 | 1.00 | Drama, Mystery, Fantasy | In Passing is a collaboration between seven different filmmakers from around the world in response … |
| Ever Since the World Ended | Documentary | 0.98 | 1.00 | Drama, Mystery, Sci-Fi | Twelve years ago, a plague swept through, wiping out most of the population; in San Francisco, only… |
| Dark Island | Horror | 0.91 | 1.00 | Thriller, Action, Sci-Fi | The Altracorp Corporation uses Mare island as a testing ground for biological weapons, but the rese… |
| A Short Film About John Bolton | Documentary | 0.99 | 1.00 | Short | A documentary film crew takes a look at the inspiration behind artist John Bolton's painting. |
| Len Bias | Documentary | 0.99 | 1.00 | Biography | From Legend to Tragedy. The name of former University of Maryland basketball superstar and Boston C… |
| Santa's Apprentice | Family | 0.99 | 1.00 | Comedy, Animation | Santa doesn't want to retire, but rules are rules and he must train someone to replace him. The luc… |
| Superman: Unbound | Sci-Fi | 1.00 | 1.00 | Action, Adventure, Animation | Offering herself as a hostage, Lois Lane is caught in an aerial confrontation between her terrorist… |
| David Holzman's Diary | Documentary | 1.00 | 1.00 | Drama, Comedy | This fake documentary which appears quite real on the surface is about a young man making a movie a… |
| La Luna | Family | 0.91 | 1.00 | Animation, Short | A fable of a young boy who is coming of age in the most peculiar of circumstances. Tonight is the v… |
